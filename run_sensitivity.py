"""Sensitivity: PV size and capacity tightness (re-planning, reserve 0.5).
Months Jan and Jul 2024, 2 seeds. Usage: python run_sensitivity.py"""
import os
from multiprocessing import Pool

import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde
from schedulers import fifo, make_lp

OUT = "results_sensitivity.csv"
import sys
SETTINGS = [("pv", 125, 0.60), ("pv", 500, 0.60), ("util", 250, 0.55), ("util", 250, 0.65)]
if len(sys.argv) > 1 and sys.argv[1] == "idle":
    SETTINGS = [("idle", 0.125, 0.60), ("idle", 0.175, 0.60)]   # idle = 50% and 70% of peak
    OUT = "results_sensitivity_idle.csv"


def one(job):
    (kind, val, util), month, seed = job
    pv = val if kind == "pv" else 250
    dc = DCConfig(pv_kwp=pv, p_idle_kw=val if kind == "idle" else 0.10)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=util, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    rows = []
    for name, s in {"FIFO": fifo, "LP (point forecast)": make_lp(cp),
                    "MO-CDE (r=0.5)": make_mocde(cp, seed=seed, reserve=0.5, risk_tol=0.01)}.items():
        m = simulator.run(s, dc, sim, truth, prov, jobs)
        m.update(method=name, setting=kind, pv_kwp=pv, util=util, p_idle_kw=dc.p_idle_kw, month=month, seed=seed,
                 objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
        rows.append(m)
    return rows


if __name__ == "__main__":
    jobs = [(st, m, s) for st in SETTINGS for m in (1, 7) for s in range(2)]
    with Pool(2) as pool:
        for rows in pool.imap_unordered(one, jobs):
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print("done", rows[0]["setting"], rows[0]["pv_kwp"], rows[0]["util"], rows[0]["month"], flush=True)
