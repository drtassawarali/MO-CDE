"""Baseline schedulers.

Signature for every scheduler:
    plan = scheduler(day_jobs, t0, fc, committed, dc)
day_jobs  : DataFrame of the day's flexible jobs (arrival, deadline, work)
t0        : absolute hour at which the planning window starts
fc        : dict of forecast arrays over the window (fixed, pv, carbon, price)
committed : flexible load already planned by earlier days, over the window
returns   : array (n_jobs, window_len) of planned server-hours
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def _marginal_kw(dc):
    """Facility kW added by one more busy server (continuous relaxation:
    with power-down, each busy server also brings 1/u_max active servers)."""
    dp = dc.p_peak_kw - dc.p_idle_kw
    idle_share = dc.p_idle_kw / dc.u_max if dc.power_down else 0.0
    return dc.pue * (dp + idle_share)


def _facility_linear(busy, dc):
    """Relaxed facility power used by planners (no ceil, no wake energy)."""
    base_idle = 0.0 if dc.power_down else dc.n_servers * dc.p_idle_kw
    return dc.pue * base_idle + _marginal_kw(dc) * busy


def _windows(day_jobs, t0, L):
    a = np.clip(day_jobs["arrival"].to_numpy() - t0, 0, L - 1)
    d = np.clip(day_jobs["deadline"].to_numpy() - t0, 0, L - 1)
    return a, d, day_jobs["work"].to_numpy()


# ---------------------------------------------------------------- FIFO ----
def fifo(day_jobs, t0, fc, committed, dc):
    """Carbon-agnostic floor: every job asks to run in full at arrival.
    The executor's queue spreads it over later hours if capacity is short."""
    L = len(fc["fixed"])
    a, _, w = _windows(day_jobs, t0, L)
    plan = np.zeros((len(w), L))
    plan[np.arange(len(w)), a] = w
    return plan


# ------------------------------------------------------- greedy carbon ----
def greedy_carbon(day_jobs, t0, fc, committed, dc):
    """Carbon Explorer-style heuristic on point forecasts.

    Jobs are placed earliest deadline first. Each job fills the hours in its
    window with the lowest marginal carbon: zero where forecast PV exceeds
    facility power, else the grid carbon intensity."""
    L = len(fc["fixed"])
    a, d, w = _windows(day_jobs, t0, L)
    busy = fc["fixed"] + committed
    free = np.maximum(0.0, dc.n_servers - busy)
    # busy servers that forecast on-site PV can power beyond the forecast load
    base_kw = _facility_linear(busy, dc)
    pv_servers = np.maximum(0.0, (fc["pv"] - base_kw) / _marginal_kw(dc))
    plan = np.zeros((len(w), L))
    for j in np.argsort(d, kind="stable"):
        need = w[j]
        hrs = np.arange(a[j], d[j] + 1)
        # first PV surplus (free carbon), then cleanest grid hours
        for pool in ("pv", "grid"):
            if need <= 1e-12:
                break
            if pool == "pv":
                cand = hrs[pv_servers[hrs] > 1e-9]
                cand = cand[np.argsort(-pv_servers[cand], kind="stable")]
            else:
                cand = hrs[np.argsort(fc["carbon"][hrs], kind="stable")]
            for t in cand:
                room = min(free[t], pv_servers[t]) if pool == "pv" else free[t]
                x = min(room, need)
                if x <= 0:
                    continue
                plan[j, t] += x
                free[t] -= x
                pv_servers[t] = max(0.0, pv_servers[t] - x)
                need -= x
                if need <= 1e-12:
                    break
        if need > 1e-12:                       # no room: queue it from arrival (ASAP)
            plan[j, a[j]] += need
    return plan


# -------------------------------------------------------------- LP ----
def make_lp(carbon_price_usd_per_kg, reserve=0.0):
    """Linear program on point forecasts (jobs are divisible across hours).

    min  sum_t (price_t/1000 + cp * carbon_t/1000) * g_t + M * sum_j u_j
    s.t. sum_t x_jt + u_j = w_j                       (each job's work)
         sum_j x_jt <= N - fixed_t - committed_t      (capacity)
         g_t >= facility_t(busy_t) + PUE*e_wake*s_t - pv_t,
                busy_t = fixed_t + committed_t + sum_j x_jt
         s_t >= (busy_t - busy_{t-1}) / u_max          (servers woken; power-down only)
         x, g, s, u >= 0
    facility_t is the continuous relaxation of the power model (no ceil), so
    this stays an LP. Passing true series instead of forecasts gives the
    perfect-foresight oracle.
    """
    def lp(day_jobs, t0, fc, committed, dc):
        L = len(fc["fixed"])
        a, d, w = _windows(day_jobs, t0, L)
        J = len(w)
        # variables: x for (job, hour in window) pairs, then g_t, s_t, u_j
        rows_j, cols_t = [], []
        for j in range(J):
            hrs = np.arange(a[j], d[j] + 1)
            rows_j.append(np.full(len(hrs), j))
            cols_t.append(hrs)
        xj = np.concatenate(rows_j)
        xt = np.concatenate(cols_t)
        nx, ng, ns, nu = len(xj), L, L, J
        # Negative day-ahead prices make  unit * max(0, .)  concave, which an
        # LP cannot represent (it becomes unbounded). Standard relaxation:
        # treat such hours as free (unit cost 0). The simulator still settles
        # the real (possibly negative) price.
        unit = np.maximum(0.0, (fc["price"] + carbon_price_usd_per_kg * fc["carbon"]) / 1000.0)
        c = np.concatenate([np.zeros(nx), unit, np.zeros(ns), np.full(nu, 1e3)])
        Z = lambda r, k: sp.csr_matrix((r, k))
        I = lambda k: sp.identity(k, format="csr")

        A_eq = sp.hstack([sp.csr_matrix((np.ones(nx), (xj, np.arange(nx))), shape=(J, nx)),
                          Z(J, ng + ns), I(J)])
        b_eq = w

        X_by_t = sp.csr_matrix((np.ones(nx), (xt, np.arange(nx))), shape=(L, nx))
        B = fc["fixed"] + committed
        cap = (1.0 - reserve) * np.maximum(0.0, dc.n_servers - B)
        A_cap = sp.hstack([X_by_t, Z(L, ng + ns + nu)])
        base = _facility_linear(B, dc) - fc["pv"]
        # marginal*sum_j x_jt - g_t + PUE*e_wake*s_t <= -base_t
        wake_kw = dc.pue * dc.e_wake_kwh if dc.power_down else 0.0
        A_grid = sp.hstack([_marginal_kw(dc) * X_by_t, -I(L), wake_kw * I(L), Z(L, nu)])
        blocks, rhs = [A_cap, A_grid], [cap, -base]
        if dc.power_down and L > 1:
            # (X_{t-1} - X_t)/u - s_t <= -(B_t - B_{t-1})/u   for t >= 1
            D = (sp.eye(L - 1, L, k=0) - sp.eye(L - 1, L, k=1)).tocsr()   # row t-1: X_{t-1} - X_t
            A_wake = sp.hstack([(D @ X_by_t) / dc.u_max, Z(L - 1, ng),
                                -sp.eye(L - 1, L, k=1, format="csr"), Z(L - 1, nu)])
            blocks.append(A_wake)
            rhs.append(-np.diff(B) / dc.u_max)
        A_ub = sp.vstack(blocks).tocsr()
        b_ub = np.concatenate(rhs)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        plan = np.zeros((J, L))
        np.add.at(plan, (xj, xt), res.x[:nx])
        unserved = res.x[nx + ng + ns:]
        plan[np.arange(J), a] += unserved      # no room: queue it from arrival (ASAP)
        return plan
    return lp


def make_cc_lp(carbon_price_usd_per_kg, eps=0.1, reserve=0.0):
    """Chance-constrained LP (scenario approximation): the LP plans against the
    (1 - eps) quantile of inflexible load and the eps quantile of PV across the
    forecast scenarios, so capacity and PV hold with probability ~ 1 - eps per hour."""
    lp = make_lp(carbon_price_usd_per_kg, reserve=reserve)

    def cc(day_jobs, t0, fc, committed, dc):
        f = dict(fc)
        f["fixed"] = np.quantile(fc["fixed_s"], 1 - eps, axis=0)
        f["pv"] = np.quantile(fc["pv_s"], eps, axis=0)
        return lp(day_jobs, t0, f, committed, dc)
    return cc
