"""Held-out test of the calibrated policy (re-planning, tight capacity).
Usage: python run_test.py <first_month> <last_month> <n_seeds>
Writes results_test_m<first>-<last>.csv (resumable).
"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import REGION, build_real
from forecast_provider import Provider
from sched_cde import make_mocde
from schedulers import fifo, greedy_carbon, make_lp

M0, M1, NS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
OUT = f"results_test_m{M0:02d}-{M1:02d}" + ("" if REGION == "caiso" else f"_{REGION}") + ".csv"
R_1PCT = float(os.environ.get("R1", 0.5))   # calibrated on Jan-Jun 2024 (95% UCB rule)
R_3PCT = float(os.environ.get("R3", 0.3))


def one(job):
    month, seed = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    runs = {"FIFO": (fifo, prov), "Greedy carbon": (greedy_carbon, prov),
            "LP (point forecast)": (make_lp(cp), prov),
            f"LP + reserve {R_1PCT:g}": (make_lp(cp, reserve=R_1PCT), prov),
            f"MO-CDE, target 3% (r={R_3PCT:g})": (make_mocde(cp, seed=seed, reserve=R_3PCT), prov),
            f"MO-CDE, target 1% (r={R_1PCT:g})": (make_mocde(cp, seed=seed, reserve=R_1PCT), prov),
            "LP oracle (true inputs)": (make_lp(cp), truth)}
    rows = []
    for name, (s, f) in runs.items():
        m = simulator.run(s, dc, sim, truth, f, jobs)
        m.update(method=name, month=month, seed=seed,
                 objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
        rows.append(m)
    return rows


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
        done = set(zip(d.month, d.seed))
    jobs = [(m, s) for s in range(NS) for m in range(M0, M1 + 1) if (m, s) not in done]
    print(len(jobs), "runs ->", OUT, flush=True)
    with Pool(2) as pool:
        for rows in pool.imap_unordered(one, jobs):
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"month {rows[0]['month']} seed {rows[0]['seed']} done", flush=True)
