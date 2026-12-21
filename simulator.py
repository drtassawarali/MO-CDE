"""Rolling day-ahead datacenter simulator.

Each day d at 00:00 the scheduler receives the flexible jobs submitted that
day, forecasts for the next `horizon_h` hours and the flexible load already
committed on earlier days. It returns a plan: server-hours per job per hour.
The executor then runs the day against the TRUE inflexible load: if the plan
does not fit, queued flexible work slips to later hours, earliest deadline
first. A job that finishes after its deadline is an SLA violation.

Power model (dc.power_down = False): all N servers stay on.
    facility_kW = PUE * (N * p_idle + (p_peak - p_idle) * busy)
Power model (dc.power_down = True): only active_t servers are on,
    active_t    = min(N, ceil(busy_t / u_max))
    facility_kW = PUE * (active_t * p_idle + (p_peak - p_idle) * busy_t
                         + e_wake * max(0, active_t - active_{t-1}))
In both cases grid_kW = max(0, facility_kW - PV_kW).
"""
import numpy as np


def active_servers(busy, dc):
    if not dc.power_down:
        return np.full(len(busy), float(dc.n_servers))
    return np.minimum(dc.n_servers, np.ceil(busy / dc.u_max - 1e-9))


def facility_kw(busy, dc):
    dp = dc.p_peak_kw - dc.p_idle_kw
    active = active_servers(busy, dc)
    wake = np.maximum(0.0, np.diff(active, prepend=active[0])) if dc.power_down else 0.0
    return dc.pue * (active * dc.p_idle_kw + dp * busy + dc.e_wake_kwh * wake)


def run(scheduler, dc, sim, truth, fc, jobs, replan=True):
    """replan=True (default, receding horizon): each day at 00:00 every
    method re-plans ALL unfinished flexible work (today's arrivals plus
    work left from earlier days); only the first 24 h of each plan are
    executed. replan=False: the earlier locked-plan variant."""
    if replan:
        return run_replan(scheduler, dc, sim, truth, fc, jobs)
    return run_locked(scheduler, dc, sim, truth, fc, jobs)


def run_replan(scheduler, dc, sim, truth, fc, jobs):
    T = sim.n_days * 24 + sim.horizon_h
    work = jobs["work"].to_numpy().astype(float)
    deadline = jobs["deadline"].to_numpy()
    arrival = jobs["arrival"].to_numpy()
    day = jobs["day"].to_numpy()
    remaining = work.copy()
    finish = np.full(len(work), -1)
    busy = np.zeros(T)
    order = np.argsort(deadline, kind="stable")
    for d in range(sim.n_days):
        t0 = 24 * d
        t1 = min(t0 + sim.horizon_h, T)
        pend = np.where((day <= d) & (remaining > 1e-9))[0]
        window_fc = fc(d, t0, t1) if callable(fc) else {k: v[t0:t1] for k, v in fc.items()}
        plan = np.zeros((len(work), t1 - t0))
        if len(pend):
            pj = jobs.iloc[pend].copy()
            pj["arrival"] = np.maximum(pj["arrival"].to_numpy(), t0)   # carried work is available now
            pj["work"] = remaining[pend]
            plan[pend] = scheduler(pj, t0, window_fc, np.zeros(t1 - t0), dc)
        last = d == sim.n_days - 1
        t_end = t1 if last else t0 + 24                 # last plan also runs its tail
        backlog = np.zeros(len(work))
        for t in range(t0, t_end):
            cap = max(0.0, dc.n_servers - truth["fixed"][t])
            demand = np.minimum(backlog + plan[:, t - t0], remaining)
            idx = order[demand[order] > 1e-12]
            served = np.zeros(len(work))
            if len(idx):
                cum = np.cumsum(demand[idx])
                ok = cum <= cap + 1e-9
                served[idx[ok]] = demand[idx[ok]]
                if not ok.all():
                    k = np.argmin(ok)
                    served[idx[k]] = max(0.0, cap - (cum[k - 1] if k > 0 else 0.0))
            backlog = demand - served
            remaining -= served
            done = (remaining <= 1e-9) & (finish < 0) & (work > 0)
            finish[done] = t
            busy[t] = truth["fixed"][t] + served.sum()
        # hours after the last plan's tail are idle except for inflexible load
    for t in range(T):
        if busy[t] == 0:
            busy[t] = truth["fixed"][t]
    return metrics(busy, finish, arrival, deadline, dc, truth)


def run_locked(scheduler, dc, sim, truth, fc, jobs):
    T = sim.n_days * 24 + sim.horizon_h
    J = len(jobs)
    plan = np.zeros((J, T), dtype=np.float64)
    committed = np.zeros(T)                       # planned flexible load, all days
    for d in range(sim.n_days):
        day_jobs = jobs.index[jobs["day"] == d].to_numpy()
        t0 = 24 * d
        t1 = min(t0 + sim.horizon_h, T)
        if callable(fc):                          # forecasts issued at t0 for [t0, t1)
            window_fc = fc(d, t0, t1)
        else:
            window_fc = {k: v[t0:t1] for k, v in fc.items()}
        p = scheduler(jobs.loc[day_jobs], t0, window_fc, committed[t0:t1].copy(), dc)
        plan[day_jobs, t0:t1] = p
        committed[t0:t1] += p.sum(axis=0)
    return execute(plan, dc, sim, truth, jobs)


def execute(plan, dc, sim, truth, jobs):
    T = plan.shape[1]
    work = jobs["work"].to_numpy()
    deadline = jobs["deadline"].to_numpy()
    arrival = jobs["arrival"].to_numpy()
    remaining = work.copy()
    backlog = np.zeros(len(work))
    finish = np.full(len(work), -1)
    busy = np.zeros(T)
    order = np.argsort(deadline, kind="stable")
    for t in range(T):
        cap = max(0.0, dc.n_servers - truth["fixed"][t])
        demand = np.minimum(backlog + plan[:, t], remaining)
        need = demand > 1e-12
        idx = order[need[order]]
        served = np.zeros(len(work))
        if len(idx):
            cum = np.cumsum(demand[idx])
            ok = cum <= cap + 1e-9
            served[idx[ok]] = demand[idx[ok]]
            k = np.argmin(ok) if not ok.all() else None
            if k is not None:
                prev = cum[k - 1] if k > 0 else 0.0
                served[idx[k]] = max(0.0, cap - prev)
        backlog = demand - served
        remaining -= served
        done = (remaining <= 1e-9) & (finish < 0) & (work > 0)
        finish[done] = t
        busy[t] = truth["fixed"][t] + served.sum()
    return metrics(busy, finish, arrival, deadline, dc, truth)


def metrics(busy, finish, arrival, deadline, dc, truth):
    fac = facility_kw(busy, dc)
    pv = truth["pv"][: len(fac)]
    grid = np.maximum(0.0, fac - pv)
    pv_used = np.minimum(fac, pv)
    unfinished = finish < 0
    late = (finish > deadline) | unfinished
    end = np.where(unfinished, len(busy), finish + 1)
    days = len(busy) / 24
    return {
        "grid_kwh": grid.sum(),
        "cost_usd_per_day": (grid * truth["price"][: len(grid)]).sum() / 1000 / days,
        "co2_kg_per_day": (grid * truth["carbon"][: len(grid)]).sum() / 1000 / days,
        "pv_self_consumption_pct": 100 * pv_used.sum() / max(pv.sum(), 1e-9),
        "sla_violation_pct": 100 * late.mean(),
        "unfinished_jobs": int(unfinished.sum()),
        "mean_turnaround_h": float((end - arrival).mean()),
        "energy_kwh_total": fac.sum(),
    }
