"""Pilot: real January 2024 inputs, all schedulers.

Usage: python run_pilot.py [n_days] [gens]
"""
import sys
import time

import numpy as np
import pandas as pd

import simulator
from config import DCConfig, SimConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde
from schedulers import fifo, greedy_carbon, make_lp


def main(n_days=7, gens=120, pv_kwp=250, seed=0, start="2024-01-01"):
    dc = DCConfig(pv_kwp=pv_kwp)
    sim = SimConfig(n_days=n_days, seed=seed)
    dc, wl, sim, truth, jobs, idx = build_real(start, dc=dc, sim=sim)
    prov = Provider(truth, idx, dc, sim, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    lp = make_lp(cp)
    log = []
    runs = {
        "FIFO": (fifo, prov),
        "Greedy carbon": (greedy_carbon, prov),
        "LP (point forecast)": (lp, prov),
        "MO-CDE (ours)": (make_mocde(cp, gens=gens, seed=seed, log=log), prov),
        "LP oracle (true inputs)": (lp, truth),
    }
    rows = {}
    for name, (sched, fc) in runs.items():
        t = time.time()
        r = simulator.run(sched, dc, sim, truth, fc, jobs)
        r["runtime_s"] = time.time() - t
        rows[name] = r
        print(f"{name}: done in {r['runtime_s']:.0f}s", flush=True)
    df = pd.DataFrame(rows).T
    b = df.loc["FIFO"]
    df["cost_saving_pct"] = 100 * (1 - df.cost_usd_per_day / b.cost_usd_per_day)
    df["co2_saving_pct"] = 100 * (1 - df.co2_kg_per_day / b.co2_kg_per_day)
    df["objective_usd_per_day"] = df.cost_usd_per_day + cp * df.co2_kg_per_day
    return df, log


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    g = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    df, log = main(n, g)
    pd.set_option("display.width", 220)
    cols = ["cost_usd_per_day", "co2_kg_per_day", "objective_usd_per_day", "cost_saving_pct",
            "co2_saving_pct", "sla_violation_pct", "pv_self_consumption_pct", "runtime_s"]
    print(df[cols].round(2).to_string())
    df.to_csv(f"results_pilot_jan2024_{n}d.csv")
    fronts = [len(x["front"]) for x in log]
    print("mean front size", np.mean(fronts), "chosen risk", np.round([x["chosen"][2] for x in log], 4))
