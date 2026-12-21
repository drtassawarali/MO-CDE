"""Notebook variant (denn) vs paper reading (cde) in the scheduler; same months/seeds
as the clustering ablation. Months Jan, Apr, Jul, Oct; seeds 0-9."""
import os
from multiprocessing import Pool
import pandas as pd
import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde
OUT = "results_denn.csv"

def one(job):
    month, seed = job
    dc = DCConfig(pv_kwp=250); sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    m = simulator.run(make_mocde(cp, seed=seed, reserve=0.5, optimizer="denn"), dc, sim, truth, prov, jobs)
    m.update(method="MO-CDE (notebook variant)", month=month, seed=seed,
             objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
    return m

if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT); done = set(zip(d.month, d.seed))
    jobs = [(m, s) for s in range(10) for m in (1, 4, 7, 10) if (m, s) not in done]
    with Pool(2) as pool:
        for m in pool.imap_unordered(one, jobs):
            pd.DataFrame([m]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print("done", m["month"], m["seed"], round(m["sla_violation_pct"], 2), flush=True)
