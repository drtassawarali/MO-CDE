"""Sensitivity to the assumed deadline-slack mix (re-planning, reserve 0.5).
Months Jan, Apr, Jul, Oct 2024, 2 seeds. Usage: python run_slack.py"""
import os
from multiprocessing import Pool

import pandas as pd

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde
from schedulers import fifo, make_lp

OUT = "results_slack.csv"
MIXES = {
    "tighter":      ((2, .4), (8, .3), (16, .2), (24, .1)),
    "urgent-heavy": ((4, .7), (12, .2), (24, .1)),
    "looser":       ((8, .4), (24, .3), (36, .2), (48, .1)),
}


def one(job):
    mix, month, seed = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim,
                                               slack_classes=MIXES[mix])
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed)
    cp = sim.carbon_price_usd_per_kg
    rows = []
    for name, s in {"FIFO": fifo, "LP (point forecast)": make_lp(cp),
                    "LP + reserve 0.5": make_lp(cp, reserve=0.5),
                    "MO-CDE (r=0.5)": make_mocde(cp, seed=seed, reserve=0.5, risk_tol=0.01)}.items():
        m = simulator.run(s, dc, sim, truth, prov, jobs)
        m.update(method=name, mix=mix, month=month, seed=seed,
                 objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"])
        rows.append(m)
    return rows


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
        done = set(zip(d["mix"], d.month, d.seed))
    jobs = [(x, m, s) for s in range(2) for x in MIXES for m in (1, 4, 7, 10) if (x, m, s) not in done]
    with Pool(int(os.environ.get("NPROC", "2"))) as pool:
        for rows in pool.imap_unordered(one, jobs):
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print("done", rows[0]["mix"], rows[0]["month"], rows[0]["seed"], flush=True)
