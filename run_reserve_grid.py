"""Policy calibration: MO-CDE capacity reserve on the calibration months.
Runs reserve in GRID x months x seeds under receding-horizon re-planning,
appending to results_reserve_<months>.csv (resumable).
Usage: python run_reserve_grid.py <first_month> <last_month> <n_seeds> [reserves...]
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

M0, M1, NS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
GRID = [float(x) for x in sys.argv[4:]] or [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
TOL = float(os.environ.get("RISK_TOL", "0"))
OUT = f"results_reserve_m{M0:02d}-{M1:02d}" + (f"_tol{TOL:g}" if TOL else "") + ("" if REGION == "caiso" else f"_{REGION}") + ".csv"


def one(job):
    month, seed, r = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    m = simulator.run(make_mocde(cp, risk_cap=0.01, seed=seed, reserve=r, risk_tol=TOL), dc, sim, truth, prov, jobs)
    m.update(month=month, seed=seed, reserve=r,
             objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
    return m


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
        done = set(zip(d.month, d.seed, d.reserve))
    jobs = [(m, s, r) for r in GRID for s in range(NS) for m in range(M0, M1 + 1)
            if (m, s, r) not in done]
    print(len(jobs), "runs ->", OUT, flush=True)
    with Pool(2) as pool:
        for m in pool.imap_unordered(one, jobs):
            pd.DataFrame([m]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"month {m['month']} seed {m['seed']} reserve {m['reserve']}: late {m['sla_violation_pct']:.2f}%", flush=True)
