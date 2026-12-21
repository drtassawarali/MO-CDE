"""MO-CDE scheduler: DE/clustered-sorted-best/1 searching day-ahead plans
under probabilistic forecasts.

Encoding (D = 2L genes for an L-hour planning window):
  key_t in [0, 1]   hourly preference: jobs fill their window's hours in
                    descending key order (shared by all jobs)
  cap_t in [0, 1]   share of forecast free capacity the plan may use in hour t
Decoder: jobs in earliest-deadline-first order fill hours of their window
by key, up to cap_t * forecast free servers; work that does not fit is
queued from the job's arrival so the executor runs it as soon as
capacity frees up. Every decoded plan is feasible by construction.

Objectives, averaged over S forecast scenarios (exact power model with
server power-down, ceil and wake-up energy -- non-convex):
  f1 = expected grid cost ($)       f2 = expected grid CO2 (kg)
  f3 = expected share of the day's flexible work finished late
The plan sent to the datacenter is picked from the final front with the
same rule for every method: minimise cost + carbon_price * CO2 among
plans whose SLA risk <= risk_cap.
"""
import numpy as np
from numba import njit

from cde import ClusteredDE, DennDE


@njit(cache=True)
def _decode(keys, caps, arr, dl, work, free):
    J, L = len(work), len(keys)
    plan = np.zeros((J, L))
    room = caps * free
    order_h = np.argsort(-keys)
    for j in range(J):                        # jobs arrive pre-sorted by deadline
        need = work[j]
        for k in range(L):
            t = order_h[k]
            if t < arr[j] or t > dl[j] or room[t] <= 1e-9:
                continue
            x = min(room[t], need)
            plan[j, t] += x
            room[t] -= x
            need -= x
            if need <= 1e-12:
                break
        if need > 1e-12:                      # no room: queue it from arrival (ASAP)
            plan[j, arr[j]] += need
    return plan


@njit(cache=True)
def _evaluate(plan, arr, dl, work, committed, fixed_s, pv_s, price, carbon,
              n_srv, p_idle, dp, pue, u_max, e_wake):
    """Execute the plan against each scenario (EDF queue, as the simulator)."""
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
        prev_active = 0.0
        for t in range(L):
            cap = max(0.0, n_srv - fixed_s[s, t] - committed[t])
            used = 0.0
            for j in range(J):                 # EDF order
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
            active = min(n_srv, np.ceil(busy / u_max - 1e-9))
            wake = max(0.0, active - prev_active) if t > 0 else 0.0
            prev_active = active
            fac = pue * (active * p_idle + dp * busy + e_wake * wake)
            g = max(0.0, fac - pv_s[s, t])
            cost += g * price[t] / 1000.0
            co2 += g * carbon[t] / 1000.0
        for j in range(J):
            if finish[j] < 0 or finish[j] > dl[j]:
                late += work[j]
    return cost / S, co2 / S, late / S / max(tot, 1e-9)


def make_mocde(carbon_price_usd_per_kg, risk_cap=0.01, np_=60, gens=120, seed=0,
               log=None, reserve=0.0, optimizer="cde", scenarios=True, risk_tol=0.0):
    """Return a scheduler with the simulator's signature.

    fc must hold point forecasts ('fixed', 'pv', 'carbon', 'price') and
    scenario arrays 'fixed_s', 'pv_s' of shape (S, L).

    Ablation switches:
      optimizer = "cde"     DE/clustered-sorted-best/1, reading of the PREP paper
                  "denn"    DE/clustered-sorted-best/1 as in the authors' original implementation (three-cluster-best form)
                  "de"      same DE without clustering (random-member differential)
                  "nsga2"   NSGA-II (pymoo), same encoding and budget
      scenarios = False     plan on the point forecast only (S = 1)"""

    def sched(day_jobs, t0, fc, committed, dc):
        L = len(fc["fixed"])
        order = np.argsort(day_jobs["deadline"].to_numpy(), kind="stable")
        jobs = day_jobs.iloc[order]
        arr = np.clip(jobs["arrival"].to_numpy() - t0, 0, L - 1).astype(np.int64)
        dl = np.clip(jobs["deadline"].to_numpy() - t0, 0, L - 1).astype(np.int64)
        work = jobs["work"].to_numpy().astype(np.float64)
        # capacity reserve: a share of forecast free capacity is held back for
        # work that will arrive after planning time (calibrated policy parameter)
        free = (1.0 - reserve) * np.maximum(0.0, dc.n_servers - fc["fixed"] - committed)
        dp = dc.p_peak_kw - dc.p_idle_kw
        fs, ps = (fc["fixed_s"], fc["pv_s"]) if scenarios else \
            (fc["fixed"][None].astype(np.float64), fc["pv"][None].astype(np.float64))
        args = (arr, dl, work, committed.astype(np.float64), fs, ps,
                fc["price"].astype(np.float64), fc["carbon"].astype(np.float64),
                float(dc.n_servers), dc.p_idle_kw, dp, dc.pue, dc.u_max, dc.e_wake_kwh)

        def objectives(X):
            out = np.empty((len(X), 3))
            for i, x in enumerate(X):
                plan = _decode(x[:L], x[L:], arr, dl, work, free)
                out[i] = _evaluate(plan, *args)
            return out

        # seed two sensible plans: run-at-arrival and greener-hours-first
        lo_carbon = 1 - (fc["carbon"] - fc["carbon"].min()) / (np.ptp(fc["carbon"]) + 1e-9)
        pv_rank = fc["pv"] / (fc["pv"].max() + 1e-9)
        seeds = np.array([np.r_[1 - np.arange(L) / L, np.ones(L)],
                          np.r_[np.clip(0.5 * lo_carbon + 0.5 * pv_rank, 0, 1), np.ones(L)],
                          np.r_[np.clip(0.5 * lo_carbon + 0.5 * pv_rank, 0, 1), np.full(L, 0.9)]])
        bounds = np.tile([0.0, 1.0], (2 * L, 1))
        if optimizer == "nsga2":
            P, Fv, nfe = _nsga2(objectives, bounds, np_, gens, seed + t0, seeds)
        elif optimizer == "denn":                    # three-cluster-best form
            de = DennDE(objectives, bounds, np_=np_, F=0.8, multi_objective=True,
                        seed=seed + t0, init=seeds)
            de.run(max_gen=gens)
            P, Fv = de.front()
            nfe = de.nfe
        else:
            de = ClusteredDE(objectives, bounds, np_=np_, multi_objective=True,
                             seed=seed + t0, init=seeds, clustered=(optimizer == "cde"))
            de.run(max_gen=gens)
            P, Fv = de.front()
            nfe = de.nfe
        ok = Fv[:, 2] <= risk_cap
        if not ok.any():
            # cap unreachable: cheapest plan within risk_tol of the lowest predicted risk
            ok = Fv[:, 2] <= Fv[:, 2].min() + risk_tol + 1e-12
        score = Fv[:, 0] + carbon_price_usd_per_kg * Fv[:, 1]
        i = np.where(ok)[0][np.argmin(score[ok])]
        if log is not None:
            entry = {"t0": t0, "front": Fv.copy(), "chosen": Fv[i].copy(), "nfe": nfe}
            if "_true_fixed" in fc:
                # calibration only: each front plan scored on the TRUE inputs of
                # this window (never used for the decision itself)
                targs = (arr, dl, work, committed.astype(np.float64),
                         fc["_true_fixed"][None].astype(np.float64),
                         fc["_true_pv"][None].astype(np.float64),
                         fc["_true_price"].astype(np.float64), fc["_true_carbon"].astype(np.float64),
                         float(dc.n_servers), dc.p_idle_kw, dp, dc.pue, dc.u_max, dc.e_wake_kwh)
                entry["front_true"] = np.array(
                    [_evaluate(_decode(p[:L], p[L:], arr, dl, work, free), *targs) for p in P])
            log.append(entry)
        plan = _decode(P[i][:L], P[i][L:], arr, dl, work, free)
        out = np.zeros_like(plan)
        out[order] = plan                       # back to the caller's job order
        return out

    return sched


def _nsga2(objectives, bounds, np_, gens, seed, seeds):
    """NSGA-II baseline (pymoo): SBX + polynomial mutation, same budget."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=len(bounds), n_obj=3, xl=bounds[:, 0], xu=bounds[:, 1])

        def _evaluate(self, X, out, *a, **k):
            out["F"] = objectives(X)

    rng = np.random.default_rng(seed)
    X0 = rng.random((np_, len(bounds)))
    X0[:len(seeds)] = seeds
    res = minimize(P(), NSGA2(pop_size=np_, sampling=X0), ("n_gen", gens + 1),
                   seed=int(seed) % (2**31), verbose=False)
    X, F = np.atleast_2d(res.X), np.atleast_2d(res.F)
    return X, F, np_ * (gens + 1)
