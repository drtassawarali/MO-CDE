"""MILP baselines and the linear-model ablation of MO-CDE (revision experiments).

Three new planners, all with the simulator's scheduler signature
    plan = scheduler(day_jobs, t0, fc, committed, dc)

make_milp(cp, reserve=0, time_limit=60, arrival_aware=False, log=None)
    Mixed-integer programme on point forecasts with the EXACT power model of
    the simulator:
        m_t  integer active servers, m_t = min(N, ceil(busy_t / u_max))
        s_t >= m_t - m_{t-1}                                      (servers woken)
        P_t  = PUE (m_t p_idle + (p_peak - p_idle) busy_t + e_wake s_t)
        g_t  = max(0, P_t - PV_t)     exact: a binary z_t is added only in hours
                                      whose unit cost is negative, so negative
                                      prices are kept, not clipped to zero
    Objective: sum_t (price_t + cp * carbon_t)/1000 * g_t + 1e3 * unserved work.
    Solved with HiGHS (scipy.optimize.milp) under a time limit; the
    optimality gap of every daily plan is logged.
    arrival_aware=True adds forecast future arrivals as phantom jobs:
    today's submitted work is repeated 24 h and 48 h later (persistence), so
    the plan leaves room for work that will be submitted tomorrow. Phantom
    work is planned but never executed.

make_mocde_linear(cp, **kw)
    MO-CDE with the planner's power model replaced by the LP's linear
    relaxation (no ceil, continuous wake-up term). Separates the effect of
    the exact power model from the effect of the search.
"""
import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp

import sched_cde
from schedulers import _windows


# ------------------------------------------------------------------ MILP ----
def make_milp(carbon_price_usd_per_kg, reserve=0.0, time_limit=60.0,
              arrival_aware=False, log=None):
    cp = carbon_price_usd_per_kg

    def plan_milp(day_jobs, t0, fc, committed, dc):
        L = len(fc["fixed"])
        a, d, w = _windows(day_jobs, t0, L)
        J_real = len(w)
        if arrival_aware:
            # phantom jobs: work arriving in the first 24 h, repeated 24 h and 48 h later
            today = a < 24
            pa, pd_, pw = [a], [d], [w]
            for shift in (24, 48):
                if shift >= L:
                    break
                aa = a[today] + shift
                keep = aa < L
                pa.append(aa[keep])
                pd_.append(np.minimum(d[today][keep] + shift, L - 1))
                pw.append(w[today][keep])
            a, d, w = np.concatenate(pa), np.concatenate(pd_), np.concatenate(pw)
        J = len(w)

        # ---- variable layout: x (job-hour pairs) | m_t | s_t | g_t | u_j | z (neg-price hours)
        xj = np.concatenate([np.full(d[j] - a[j] + 1, j) for j in range(J)])
        xt = np.concatenate([np.arange(a[j], d[j] + 1) for j in range(J)])
        nx = len(xj)
        unit = (fc["price"] + cp * fc["carbon"]) / 1000.0           # $/kWh, may be < 0
        neg = np.where(unit < 0)[0]
        nz = len(neg)
        ox, om, os_, og, ou, oz = 0, nx, nx + L, nx + 2 * L, nx + 3 * L, nx + 3 * L + J
        of = oz + nz                          # f_t = 1 when all N servers are on
        nv = of + L

        c = np.zeros(nv)
        c[og:og + L] = unit
        c[ou:ou + J] = 1e3

        integrality = np.zeros(nv)
        integrality[om:om + L] = 1
        integrality[oz:oz + nz] = 1
        integrality[of:of + L] = 1

        lb = np.zeros(nv)
        ub = np.full(nv, np.inf)
        ub[om:om + L] = dc.n_servers
        ub[oz:oz + nz] = 1

        B = fc["fixed"] + committed
        cap = (1.0 - reserve) * np.maximum(0.0, dc.n_servers - B)
        ub[of:of + L] = (B + cap > dc.u_max * dc.n_servers).astype(float)   # f_t can be 1 only where the cap can bind
        dp = dc.p_peak_kw - dc.p_idle_kw
        Mbig = dc.pue * dc.n_servers * (dc.p_peak_kw + dc.e_wake_kwh) + 1.0

        X_by_t = sp.csr_matrix((np.ones(nx), (xt, np.arange(nx))), shape=(L, nx))
        rows, lo, hi = [], [], []

        def block(parts, l, h):
            A = sp.hstack(parts, format="csr")
            rows.append(A); lo.append(l); hi.append(h)

        Z = lambda r, k: sp.csr_matrix((r, k))
        I = lambda k: sp.identity(k, format="csr")
        # (1) each job's work: sum_t x_jt + u_j = w_j
        A_job = sp.csr_matrix((np.ones(nx), (xj, np.arange(nx))), shape=(J, nx))
        block([A_job, Z(J, 3 * L), I(J), Z(J, nz + L)], w, w)
        # (2) capacity: sum_j x_jt <= cap_t (real and phantom work share it)
        block([X_by_t, Z(L, 3 * L + J + nz + L)], np.full(L, -np.inf), cap)
        # (3) m_t = min(N, ceil(busy_t/u_max)), busy_t = B_t + X_t:
        #     lower:  u_max m_t - X_t + BIG f_t >= B_t     (relaxed when all servers are on)
        #             m_t - N f_t >= 0                      (f_t = 1 forces m_t = N)
        #     upper:  u_max m_t - X_t <= B_t + u_max (1 - 1e-6)
        BIG = dc.n_servers * 2.0
        block([-X_by_t, dc.u_max * I(L), Z(L, 2 * L + J + nz), BIG * I(L)], B, np.full(L, np.inf))
        block([Z(L, nx), I(L), Z(L, 2 * L + J + nz), -dc.n_servers * I(L)], np.zeros(L), np.full(L, np.inf))
        block([-X_by_t, dc.u_max * I(L), Z(L, 2 * L + J + nz + L)], np.full(L, -np.inf), B + dc.u_max * (1 - 1e-6))
        # (4) wake-up: s_t - m_t + m_{t-1} >= 0  (t >= 1)
        if L > 1:
            Dm = (sp.eye(L - 1, L, k=0) - sp.eye(L - 1, L, k=1)).tocsr()   # m_{t-1} - m_t
            block([Z(L - 1, nx), Dm, sp.eye(L - 1, L, k=1, format="csr"), Z(L - 1, L + J + nz + L)],
                  np.zeros(L - 1), np.full(L - 1, np.inf))
        # (5) grid >= facility - PV:
        #     g_t - PUE(p_idle m_t + dp X_t + e_wake s_t) >= PUE dp B_t - PV_t
        pv = fc["pv"]
        block([-dc.pue * dp * X_by_t, -dc.pue * dc.p_idle_kw * I(L), -dc.pue * dc.e_wake_kwh * I(L),
               I(L), Z(L, J + nz + L)], dc.pue * dp * B - pv, np.full(L, np.inf))
        # (6) exact max(0, .) only where the unit cost is negative (otherwise the
        #     minimisation already pushes g_t down to max(0, P_t - PV_t)):
        #     g_t <= P_t - PV_t + M (1 - z_t)   and   g_t <= M z_t
        if nz:
            Sel = sp.csr_matrix((np.ones(nz), (np.arange(nz), neg)), shape=(nz, L))
            block([dc.pue * dp * (Sel @ X_by_t), dc.pue * dc.p_idle_kw * Sel, dc.pue * dc.e_wake_kwh * Sel,
                   -Sel, Z(nz, J), -Mbig * I(nz), Z(nz, L)],
                  -(dc.pue * dp * B[neg] - pv[neg]) - Mbig, np.full(nz, np.inf))
            block([Z(nz, nx + 2 * L), Sel, Z(nz, J), -Mbig * I(nz), Z(nz, L)],
                  np.full(nz, -np.inf), np.zeros(nz))

        cons = LinearConstraint(sp.vstack(rows, format="csr"), np.concatenate(lo), np.concatenate(hi))
        res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
                   options={"time_limit": float(time_limit), "disp": False, "mip_rel_gap": 1e-4})
        if res.x is None:
            raise RuntimeError(f"MILP found no solution at t0={t0}: {res.message}")
        if log is not None:
            log.append({"t0": t0, "status": res.status, "gap": getattr(res, "mip_gap", np.nan),
                        "n_jobs": J_real, "n_phantom": J - J_real, "n_neg_hours": nz})
        plan = np.zeros((J, L))
        np.add.at(plan, (xj, xt), res.x[ox:ox + nx])
        plan[np.arange(J), a] += res.x[ou:ou + J]          # unplaced work: queue from arrival
        return plan[:J_real]                               # phantom work is never executed

    return plan_milp


# ------------------------------------------------- MO-CDE, linear model ----
@njit(cache=True)
def _evaluate_linear(plan, arr, dl, work, committed, fixed_s, pv_s, price, carbon,
                     n_srv, p_idle, dp, pue, u_max, e_wake):
    """As sched_cde._evaluate, but with the LP's relaxed power model:
    active = busy / u_max (no ceil) and a continuous wake-up term."""
    J, L = plan.shape
    S = fixed_s.shape[0]
    cost = 0.0
    co2 = 0.0
    late = 0.0
    tot = work.sum()
    for s in range(S):
        remaining = work.copy()
        backlog = np.zeros(J)
        finish = np.full(J, -1)
        prev_busy = 0.0
        for t in range(L):
            cap = max(0.0, n_srv - fixed_s[s, t] - committed[t])
            used = 0.0
            for j in range(J):
                dem = min(backlog[j] + plan[j, t], remaining[j])
                if dem <= 1e-12:
                    backlog[j] = 0.0
                    continue
                x = min(dem, cap - used)
                if x < 0:
                    x = 0.0
                used += x
                backlog[j] = dem - x
                remaining[j] -= x
                if remaining[j] <= 1e-9 and finish[j] < 0:
                    finish[j] = t
            busy = fixed_s[s, t] + committed[t] + used
            wake = max(0.0, (busy - prev_busy) / u_max) if t > 0 else 0.0
            prev_busy = busy
            fac = pue * (busy * (dp + p_idle / u_max) + e_wake * wake)
            g = max(0.0, fac - pv_s[s, t])
            cost += g * price[t] / 1000.0
            co2 += g * carbon[t] / 1000.0
        for j in range(J):
            if finish[j] < 0 or finish[j] > dl[j]:
                late += work[j]
    return cost / S, co2 / S, late / S / max(tot, 1e-9)


def make_mocde_linear(carbon_price_usd_per_kg, **kw):
    inner = sched_cde.make_mocde(carbon_price_usd_per_kg, **kw)

    def sched(*args, **kwargs):
        exact = sched_cde._evaluate
        sched_cde._evaluate = _evaluate_linear          # planner sees the linear model only
        try:
            return inner(*args, **kwargs)
        finally:
            sched_cde._evaluate = exact
    return sched
