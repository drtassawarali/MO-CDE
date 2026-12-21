"""Arrival-aware MO-CDE (revision experiment).

Same search, encoding, decoder and exact power model as sched_cde.make_mocde,
with one change: the plan also has to make room for work that will be
submitted AFTER planning time.

Phantom jobs (forecast future arrivals)
    Work arriving in the first 24 h of the window is repeated 24 h and 48 h
    later (persistence), exactly as the arrival-aware MILP does
    (milp_baselines.make_milp(arrival_aware=True)), so both arrival-aware
    planners see the same arrival forecast.
Arrival uncertainty
    In each forecast scenario s, the phantom work of each repeated day is
    scaled by a lognormal factor with log-sd `arrival_sigma` and mean 1
    (one factor per scenario and day), so the risk objective sees days with
    more and with less new work than forecast. arrival_sigma = 0 gives
    plain persistence.
Objectives
    f1, f2 as before (phantom work contributes load, so its energy counts);
    f3 = expected share of REAL work finished late. Phantom work is planned
    but never sent to the data centre.

With phantom=False the scheduler is identical to sched_cde.make_mocde
(same plans for the same seed); smoke_test() in run_revision.py checks this.
"""
import numpy as np
from numba import njit

from cde import ClusteredDE
from sched_cde import _decode


@njit(cache=True)
def _evaluate_aa(plan, scale, real, arr, dl, work, committed, fixed_s, pv_s, price, carbon,
                 n_srv, p_idle, dp, pue, u_max, e_wake):
    """As sched_cde._evaluate, but in scenario s job j's planned work and size
    are multiplied by scale[s, j] (1 for real jobs), and only real jobs count
    towards lateness."""
    J, L = plan.shape
    S = fixed_s.shape[0]
    cost = 0.0
    co2 = 0.0
    late = 0.0
    tot = 0.0
    for j in range(J):
        if real[j]:
            tot += work[j]
    for s in range(S):
        remaining = work * scale[s]
        backlog = np.zeros(J)
        finish = np.full(J, -1)
        prev_active = 0.0
        for t in range(L):
            cap = max(0.0, n_srv - fixed_s[s, t] - committed[t])
            used = 0.0
            for j in range(J):                 # EDF order
                dem = min(backlog[j] + plan[j, t] * scale[s, j], remaining[j])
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
            active = min(n_srv, np.ceil(busy / u_max - 1e-9))
            wake = max(0.0, active - prev_active) if t > 0 else 0.0
            prev_active = active
            fac = pue * (active * p_idle + dp * busy + e_wake * wake)
            g = max(0.0, fac - pv_s[s, t])
            cost += g * price[t] / 1000.0
            co2 += g * carbon[t] / 1000.0
        for j in range(J):
            if real[j] and (finish[j] < 0 or finish[j] > dl[j]):
                late += work[j]
    return cost / S, co2 / S, late / S / max(tot, 1e-9)


def _phantoms(a, d, w, L, raw):
    """Today's arrivals repeated 24 h and 48 h later (as the arrival-aware MILP).
    Returns arrival, deadline, work, the day shift (1 or 2) and the unclipped
    deadline (sort key) of each phantom."""
    today = a < 24
    pa, pd_, pw, ps, pk = [], [], [], [], []
    for k, shift in enumerate((24, 48), 1):
        if shift >= L:
            break
        aa = a[today] + shift
        keep = aa < L
        pa.append(aa[keep])
        pd_.append(np.minimum(d[today][keep] + shift, L - 1))
        pw.append(w[today][keep])
        ps.append(np.full(keep.sum(), k))
        pk.append(raw[today][keep] + shift)
    if not pa:
        e = np.zeros(0, np.int64)
        return e, e, np.zeros(0), e, e
    return (np.concatenate(pa).astype(np.int64), np.concatenate(pd_).astype(np.int64),
            np.concatenate(pw).astype(np.float64), np.concatenate(ps).astype(np.int64),
            np.concatenate(pk).astype(np.int64))


def make_mocde_aa(carbon_price_usd_per_kg, risk_cap=0.01, np_=60, gens=120, seed=0,
                  reserve=0.0, arrival_sigma=0.2, phantom=True, risk_tol=0.0, log=None):
    """Scheduler with the simulator's signature (see sched_cde.make_mocde)."""

    def sched(day_jobs, t0, fc, committed, dc):
        L = len(fc["fixed"])
        n_real = len(day_jobs)
        a = np.clip(day_jobs["arrival"].to_numpy() - t0, 0, L - 1).astype(np.int64)
        d = np.clip(day_jobs["deadline"].to_numpy() - t0, 0, L - 1).astype(np.int64)
        w = day_jobs["work"].to_numpy().astype(np.float64)
        raw = day_jobs["deadline"].to_numpy().astype(np.int64) - t0     # unclipped, for the EDF order
        if phantom:
            pa, pdl, pw, pshift, pkey = _phantoms(a, d, w, L, raw)
        else:
            pa = pdl = pshift = pkey = np.zeros(0, np.int64)
            pw = np.zeros(0)
        A = np.r_[a, pa]
        D = np.r_[d, pdl]
        W = np.r_[w, pw]
        is_real = np.r_[np.ones(n_real, np.bool_), np.zeros(len(pw), np.bool_)]
        # EDF order over real and phantom jobs together; stable, so with no
        # phantoms the order is exactly sched_cde's
        order = np.argsort(np.r_[raw, pkey], kind="stable")
        arr, dl, work, real = A[order], D[order], W[order], is_real[order]

        free = (1.0 - reserve) * np.maximum(0.0, dc.n_servers - fc["fixed"] - committed)
        dp = dc.p_peak_kw - dc.p_idle_kw
        fs, ps = fc["fixed_s"], fc["pv_s"]
        S = fs.shape[0]
        # per-scenario size of every job: 1 for real work, a lognormal draw per
        # (scenario, repeated day) for phantom work
        scale = np.ones((S, len(W)))
        if len(pw) and arrival_sigma > 0:
            rng = np.random.default_rng(10_007 * (seed + 1) + t0)
            fac = np.exp(arrival_sigma * rng.standard_normal((S, 3)) - arrival_sigma ** 2 / 2)
            scale[:, n_real:] = fac[:, pshift]
        scale = scale[:, order]
        args = (scale, real, arr, dl, work, committed.astype(np.float64), fs, ps,
                fc["price"].astype(np.float64), fc["carbon"].astype(np.float64),
                float(dc.n_servers), dc.p_idle_kw, dp, dc.pue, dc.u_max, dc.e_wake_kwh)

        def objectives(X):
            out = np.empty((len(X), 3))
            for i, x in enumerate(X):
                plan = _decode(x[:L], x[L:], arr, dl, work, free)
                out[i] = _evaluate_aa(plan, *args)
            return out

        lo_carbon = 1 - (fc["carbon"] - fc["carbon"].min()) / (np.ptp(fc["carbon"]) + 1e-9)
        pv_rank = fc["pv"] / (fc["pv"].max() + 1e-9)
        seeds = np.array([np.r_[1 - np.arange(L) / L, np.ones(L)],
                          np.r_[np.clip(0.5 * lo_carbon + 0.5 * pv_rank, 0, 1), np.ones(L)],
                          np.r_[np.clip(0.5 * lo_carbon + 0.5 * pv_rank, 0, 1), np.full(L, 0.9)]])
        bounds = np.tile([0.0, 1.0], (2 * L, 1))
        de = ClusteredDE(objectives, bounds, np_=np_, multi_objective=True,
                         seed=seed + t0, init=seeds, clustered=True)
        de.run(max_gen=gens)
        P, Fv = de.front()
        ok = Fv[:, 2] <= risk_cap
        if not ok.any():
            ok = Fv[:, 2] <= Fv[:, 2].min() + risk_tol + 1e-12
        score = Fv[:, 0] + carbon_price_usd_per_kg * Fv[:, 1]
        i = np.where(ok)[0][np.argmin(score[ok])]
        if log is not None:
            log.append({"t0": t0, "chosen": Fv[i].copy(), "n_jobs": n_real, "n_phantom": len(pw)})
        plan = _decode(P[i][:L], P[i][L:], arr, dl, work, free)
        full = np.zeros_like(plan)
        full[order] = plan                       # back to [real..., phantom...]
        return full[:n_real]                     # phantom work is never executed

    return sched
