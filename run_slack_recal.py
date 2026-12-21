"""Slack-mix sensitivity, MO-CDE with re-calibrated reserves.
Usage: python run_slack_recal.py"""
import os
from multiprocessing import Pool

import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from run_slack import MIXES
from sched_cde import make_mocde

OUT = "results_slack_recal.csv"
GRID = {"tighter": (0.6, 0.7), "urgent-heavy": (0.6, 0.7), "looser": (0.2, 0.3)}


def one(job):
    mix, r, month, seed = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim,
                                               slack_classes=MIXES[mix])
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    m = simulator.run(make_mocde(cp, seed=seed, reserve=r, risk_tol=0.01), dc, sim, truth, prov, jobs)
    m.update(method=f"MO-CDE (r={r:g})", mix=mix, reserve=r, month=month, seed=seed,
             objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
    return m


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
        done = set(zip(d["mix"], d.reserve, d.month, d.seed))
    jobs = [(x, r, m, s) for x, rs in GRID.items() for r in rs for s in range(2) for m in (1, 4, 7, 10)
            if (x, r, m, s) not in done]
    with Pool(2) as pool:
        for m in pool.imap_unordered(one, jobs):
            pd.DataFrame([m]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print("done", m["mix"], m["reserve"], m["month"], m["seed"], round(m["sla_violation_pct"], 2), flush=True)
