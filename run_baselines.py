"""Run all baseline schedulers on one input set and print a results table.

Usage: python run_baselines.py [seed]
"""
import sys
import time

import pandas as pd

from config import SimConfig
from data import build_inputs
from schedulers import fifo, greedy_carbon, make_lp
import simulator


def main(seed=0):
    sim = SimConfig(seed=seed)
    dc, wl, sim, truth, fc, jobs = build_inputs(sim=sim)
    lp = make_lp(sim.carbon_price_usd_per_kg)
    runs = {
        "FIFO": (fifo, fc),
        "Greedy carbon": (greedy_carbon, fc),
        "LP (point forecast)": (lp, fc),
        "LP oracle (true inputs)": (lp, truth),
    }
    rows = {}
    for name, (sched, f) in runs.items():
        t = time.time()
        rows[name] = simulator.run(sched, dc, sim, truth, f, jobs)
        rows[name]["runtime_s"] = time.time() - t
    df = pd.DataFrame(rows).T
    base = df.loc["FIFO"]
    df["cost_saving_pct"] = 100 * (1 - df["cost_usd_per_day"] / base["cost_usd_per_day"])
    df["co2_saving_pct"] = 100 * (1 - df["co2_kg_per_day"] / base["co2_kg_per_day"])
    return df, jobs


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    df, jobs = main(seed)
    pd.set_option("display.width", 200)
    print(f"jobs: {len(jobs)}   (synthetic test data)")
    print(df.round(2).to_string())
