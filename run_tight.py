"""Tight-capacity experiment: all 12 months of 2024, 5 seeds, all schedulers.

Usage: python run_tight.py [util] [flex] [n_seeds]
Writes one CSV row per (month, seed, method) to results_tight_<util>_<flex>.csv,
appending as runs finish so an interrupted sweep can resume.
"""
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde
from schedulers import fifo, greedy_carbon, make_lp

UTIL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.60
FLEX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 5
OUT = f"results_tight_{UTIL:.2f}_{FLEX:.2f}.csv"


def one(job):
    month, seed = job
    start = f"2024-{month:02d}-01"
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=UTIL, flex_share=FLEX)
    dc, wl, sim, truth, jobs, idx = build_real(start, dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    lp = make_lp(cp)
    runs = {"FIFO": (fifo, prov), "Greedy carbon": (greedy_carbon, prov),
            "LP (point forecast)": (lp, prov),
            "MO-CDE (ours)": (make_mocde(cp, risk_cap=0.01, seed=seed), prov),
            "LP oracle (true inputs)": (lp, truth)}
    rows = []
    for name, (sched, fc) in runs.items():
        t = time.time()
        r = simulator.run(sched, dc, sim, truth, fc, jobs)
        r.update(method=name, month=month, seed=seed, runtime_s=time.time() - t,
                 objective_usd_per_day=r["cost_usd_per_day"] + cp * r["co2_kg_per_day"])
        rows.append(r)
    return rows


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
        done = set(zip(d.month, d.seed))
    jobs = [(m, s) for s in range(NSEED) for m in range(1, 13) if (m, s) not in done]
    print(f"{len(jobs)} runs to do -> {OUT}", flush=True)
    with Pool(2) as pool:
        for rows in pool.imap_unordered(one, jobs):
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"month {rows[0]['month']} seed {rows[0]['seed']} done", flush=True)
