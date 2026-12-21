"""Step 1 of risk calibration: on the calibration months (Jan-Jun 2024),
run MO-CDE and log, for every day, every Pareto-front plan's
  predicted objectives (forecast scenarios) and
  true-input objectives (actual load, PV, price, carbon of that window).
Saves calib_log.pkl. Usage: python run_calibration.py
"""
import pickle
from multiprocessing import Pool

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from sched_cde import make_mocde

UTIL, FLEX = 0.60, 0.35


def one(job):
    month, seed = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=28, seed=seed)
    wl = WorkloadConfig(fixed_mean_util=UTIL, flex_share=FLEX)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=seed, log_truth=True)
    log = []
    simulator.run(make_mocde(sim.carbon_price_usd_per_kg, risk_cap=0.01, seed=seed, log=log),
                  dc, sim, truth, prov, jobs)
    for e in log:
        e.update(month=month, seed=seed)
    return log


if __name__ == "__main__":
    jobs = [(m, s) for s in range(5) for m in range(1, 7)]
    out = []
    with Pool(2) as pool:
        for lg in pool.imap_unordered(one, jobs):
            out += lg
            print(f"month {lg[0]['month']} seed {lg[0]['seed']}: {len(lg)} days", flush=True)
    pickle.dump(out, open("calib_log.pkl", "wb"))
    print("saved", len(out), "day-fronts")
