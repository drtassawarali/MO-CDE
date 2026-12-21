"""Robustness test: day-to-day variation in job arrivals.

The Alibaba trace covers 8 days and is tiled over each month, so tomorrow's
arrivals are unusually easy to predict. Here the submitted work is perturbed:
    work_j <- work_j * F_day(j) * G_hour(j)
    F ~ lognormal with log-sd sigma (one factor per day, mean 1)
    G ~ lognormal with log-sd sigma/2 (one factor per arrival hour, mean 1)
Every method runs on the same perturbed workload (paired). The capacity
reserve (50%) and the arrival forecast (persistence of today's arrivals) keep
the settings designed on the unperturbed data.

Usage from Python or a notebook:
    import run_perturb
    run_perturb.run_all(sigmas=(0.2, 0.3), reps=range(3), months=range(7, 13), processes=8)
Writes results_perturb_m07-12.csv (resumable).
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from run_milp import R_1PCT, make
from schedulers import fifo

METHODS = ["FIFO", "LP (point forecast)", f"MILP + reserve {R_1PCT:g}",
           "MILP, arrival-aware", f"MO-CDE, target 1% (r={R_1PCT:g})"]


def perturb(jobs, sigma, seed):
    rng = np.random.default_rng(seed)
    n_days = int(jobs["day"].max()) + 1
    n_hours = int(jobs["arrival"].max()) + 1
    F = np.exp(sigma * rng.standard_normal(n_days) - sigma ** 2 / 2)
    G = np.exp(0.5 * sigma * rng.standard_normal(n_hours) - (0.5 * sigma) ** 2 / 2)
    j = jobs.copy()
    j["work"] = j["work"].to_numpy() * F[j["day"].to_numpy()] * G[j["arrival"].to_numpy()]
    return j


def one(job):
    method, month, sigma, rep, n_days = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=n_days, seed=rep)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    jobs = perturb(jobs, sigma, seed=10_000 * rep + 100 * month + int(round(100 * sigma)))
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=rep)
    cp = sim.carbon_price_usd_per_kg
    sched = fifo if method == "FIFO" else make(method, cp, rep, [])
    t = time.time()
    m = simulator.run(sched, dc, sim, truth, prov, jobs)
    m.update(method=method, month=month, sigma=sigma, rep=rep, n_days=n_days,
             objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"],
             work_total=float(jobs["work"].sum()), runtime_s=time.time() - t)
    return m


def run_all(sigmas=(0.2, 0.3), reps=range(3), months=range(7, 13), processes=8, n_days=28,
            out="results_perturb_m07-12.csv"):
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.method, d.month, d.sigma, d.rep))
    # slowest methods first, so the pool stays busy to the end
    order = ["MILP, arrival-aware", f"MILP + reserve {R_1PCT:g}", f"MO-CDE, target 1% (r={R_1PCT:g})",
             "LP (point forecast)", "FIFO"]
    todo = [(m, mo, s, r, n_days) for m in order for s in sigmas for r in reps for mo in months
            if (m, mo, s, r) not in done]
    print(f"{len(todo)} runs to do -> {out}", flush=True)
    t0 = time.time()
    with Pool(processes) as pool:
        for k, m in enumerate(pool.imap_unordered(one, todo), 1):
            pd.DataFrame([m]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"[{k}/{len(todo)}] sigma {m['sigma']:.1f} {m['method']:<30s} month {m['month']:2d} rep {m['rep']}: "
                  f"late {m['sla_violation_pct']:5.2f}%  cost+carbon {m['objective_usd_per_day']:7.2f}  "
                  f"({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
    return out


def summary(out="results_perturb_m07-12.csv"):
    d = pd.read_csv(out)
    mo = d.groupby(["sigma", "method", "month"])[["objective_usd_per_day", "sla_violation_pct"]].mean()
    return mo.groupby(["sigma", "method"]).mean().round(2).unstack("sigma")
