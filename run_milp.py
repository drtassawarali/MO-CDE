"""Revision experiments: MILP baselines and MO-CDE with the linear power model.

Held-out months (July-December 2024), same set-up as run_test.py, except that
every method gets its own forecast Provider with the same seed, so all
methods plan against identical forecast scenarios.

Point forecasts do not depend on the seed, so the LP and MILP planners are
deterministic: they run once per month (seed 0). The MO-CDE variants run with
5 seeds.

Usage from Python or a notebook:
    import run_milp
    run_milp.run_all(months=range(7, 13), seeds=range(5), processes=2)
Results are appended to results_milp_m07-12.csv (resumable: finished
(method, month, seed) runs are skipped). Per-plan MILP solver statistics go to
milp_solver_log.csv.
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import REGION, build_real
from forecast_provider import Provider
from milp_baselines import make_milp, make_mocde_linear
from sched_cde import make_mocde
from schedulers import make_lp

R_1PCT = float(os.environ.get("R1", 0.5 if REGION == "caiso" else 0.7))
TIME_LIMIT = float(os.environ.get("MILP_TIME_LIMIT", 60))
SUFFIX = "" if REGION == "caiso" else f"_{REGION}"

DETERMINISTIC = ["LP (point forecast)", "MILP (point forecast)",
                 f"MILP + reserve {R_1PCT:g}", "MILP, arrival-aware"]
STOCHASTIC = [f"MO-CDE, target 1% (r={R_1PCT:g})", f"MO-CDE, linear power model (r={R_1PCT:g})"]


def make(method, cp, seed, log):
    if method == "LP (point forecast)":
        return make_lp(cp)
    if method == "MILP (point forecast)":
        return make_milp(cp, time_limit=TIME_LIMIT, log=log)
    if method.startswith("MILP + reserve"):
        return make_milp(cp, reserve=R_1PCT, time_limit=TIME_LIMIT, log=log)
    if method == "MILP, arrival-aware":
        return make_milp(cp, arrival_aware=True, time_limit=TIME_LIMIT, log=log)
    if method.startswith("MO-CDE, target 1%"):
        return make_mocde(cp, seed=seed, reserve=R_1PCT)
    if method.startswith("MO-CDE, linear"):
        return make_mocde_linear(cp, seed=seed, reserve=R_1PCT)
    raise ValueError(method)


def one(job):
    method, month, seed, n_days = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=n_days, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)   # fresh: same forecasts for every method
    cp = sim.carbon_price_usd_per_kg
    log = []
    t = time.time()
    m = simulator.run(make(method, cp, seed, log), dc, sim, truth, prov, jobs)
    m.update(method=method, month=month, seed=seed, n_days=n_days,
             objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"],
             runtime_s=time.time() - t)
    for e in log:
        e.update(method=method, month=month, seed=seed)
    return m, log


def jobs_to_run(out, months, seeds, n_days):
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.method, d.month, d.seed))
    todo = [(mth, mo, 0, n_days) for mo in months for mth in DETERMINISTIC]
    todo += [(mth, mo, s, n_days) for s in seeds for mo in months for mth in STOCHASTIC]
    return [j for j in todo if (j[0], j[1], j[2]) not in done]


def run_all(months=range(7, 13), seeds=range(5), processes=2, n_days=28, out=None):
    out = out or f"results_milp_m{min(months):02d}-{max(months):02d}{SUFFIX}.csv"
    logf = out.replace("results_", "milp_solver_log_")
    todo = jobs_to_run(out, months, seeds, n_days)
    print(f"{len(todo)} runs to do -> {out}", flush=True)
    t0 = time.time()
    with Pool(processes) as pool:
        for k, (m, log) in enumerate(pool.imap_unordered(one, todo), 1):
            pd.DataFrame([m]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            if log:
                pd.DataFrame(log).to_csv(logf, mode="a", header=not os.path.exists(logf), index=False)
            el = (time.time() - t0) / 60
            print(f"[{k}/{len(todo)}] {m['method']:<38s} month {m['month']:2d} seed {m['seed']}: "
                  f"late {m['sla_violation_pct']:5.2f}%  cost+carbon {m['objective_usd_per_day']:7.2f} $/day  "
                  f"({m['runtime_s'] / 60:.1f} min; {el:.0f} min elapsed)", flush=True)
    return out


def summary(out="results_milp_m07-12.csv", test="results_test_m07-12.csv"):
    """Month-level table: each method's mean over seeds within a month, then over months,
    with paired differences against MO-CDE (1% target) of this run."""
    d = pd.read_csv(out)
    mo = d.groupby(["method", "month"])[["cost_usd_per_day", "co2_kg_per_day",
                                         "objective_usd_per_day", "sla_violation_pct"]].mean()
    tab = mo.groupby("method").mean().round(2)
    ref = [m for m in tab.index if m.startswith("MO-CDE, target 1%")][0]
    piv = mo.unstack("method")
    for col, name in [("objective_usd_per_day", "d_obj_vs_MO-CDE"), ("sla_violation_pct", "d_late_vs_MO-CDE")]:
        diff = piv[col].sub(piv[col][ref], axis=0)
        tab[name] = diff.mean().round(2)
    if os.path.exists(test):
        t = pd.read_csv(test)
        lp_old = t[t.method == "LP (point forecast)"].groupby("month").objective_usd_per_day.mean()
        lp_new = piv["objective_usd_per_day"].get("LP (point forecast)")
        if lp_new is not None:
            print("LP check against results_test (max abs diff, $/day):",
                  float((lp_new - lp_old.reindex(lp_new.index)).abs().max()))
    return tab
