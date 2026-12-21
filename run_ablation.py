"""Ablations and the chance-constrained LP baseline (re-planning, tight capacity).
Months Jan, Apr, Jul, Oct 2024; 3 seeds. Usage: python run_ablation.py"""
import os
from multiprocessing import Pool

import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde
from schedulers import make_cc_lp

OUT = "results_ablation.csv"
R = 0.5


def one(job):
    month, seed = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    runs = {"MO-CDE (full)": make_mocde(cp, seed=seed, reserve=R),
            "w/o clustering (MO-DE)": make_mocde(cp, seed=seed, reserve=R, optimizer="de"),
            "NSGA-II": make_mocde(cp, seed=seed, reserve=R, optimizer="nsga2"),
            "w/o scenarios (point forecast)": make_mocde(cp, seed=seed, reserve=R, scenarios=False),
            "CC-LP eps=0.10": make_cc_lp(cp, eps=0.10),
            "CC-LP eps=0.05": make_cc_lp(cp, eps=0.05),
            "CC-LP eps=0.10 + reserve 0.5": make_cc_lp(cp, eps=0.10, reserve=R)}
    rows = []
    for name, s in runs.items():
        m = simulator.run(s, dc, sim, truth, prov, jobs)
        m.update(method=name, month=month, seed=seed,
                 objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
        rows.append(m)
    return rows


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT); done = set(zip(d.month, d.seed))
    jobs = [(m, s) for s in range(3) for m in (1, 4, 7, 10) if (m, s) not in done]
    print(len(jobs), "runs", flush=True)
    with Pool(2) as pool:
        for rows in pool.imap_unordered(one, jobs):
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"month {rows[0]['month']} seed {rows[0]['seed']} done", flush=True)
