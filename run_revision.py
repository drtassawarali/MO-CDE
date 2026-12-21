"""Revision batches: arrival-aware MO-CDE, recalibrated reserves, perturbed
arrivals and a carbon-price sweep (Sacramento, 2024).

Run from a notebook in this folder, one batch at a time (each is resumable:
finished runs are skipped, so a stopped batch can simply be started again):

    import run_revision as rr
    rr.smoke_test()                       # ~5 min, checks before the long runs
    rr.calibrate(processes=8)             # Jan-Jun reserve grids     -> results_rev_calib.csv
    rr.pick_reserves()                    # 95% UCB <= 1% rule         -> reserves_rev.json
    rr.heldout(processes=8)               # Jul-Dec, sigma 0..0.3      -> results_rev_heldout.csv
    rr.sweep(processes=8)                 # carbon price 0..200 $/t    -> results_rev_sweep.csv

Every run also reports late WORK (late_work_pct), not only late job groups
(sla_violation_pct), and the arrival perturbation it ran under.

Perturbation (as run_perturb.py): job work * F_day * G_hour, F lognormal with
log-sd sigma, G with sigma/2, both mean 1; the same perturbed workload for every
method in a (month, sigma, rep) cell. sigma = 0 is the unperturbed trace.
"""
import json
import os

# One math thread per worker process: with several processes, numpy/MKL/numba
# thread pools in every worker compete for the same cores (very slow on Windows).
# Does not change any result. Set before numpy is imported in the workers.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

import simulator
from config import DCConfig, SimConfig, WorkloadConfig
from data_real import build_real
from forecast_provider import Provider
from milp_baselines import make_milp
from sched_cde import make_mocde
from sched_cde_aa import make_mocde_aa
from schedulers import fifo, make_lp

R_OLD = 0.5                                   # reserve calibrated on the unperturbed trace
SIGMAS = (0.0, 0.1, 0.2, 0.3)
GRID = (0.0, 0.1, 0.2, 0.3, 0.5)
ARRIVAL_SIGMA = 0.2                           # spread of the arrival scenarios (MO-CDE-AA)
TARGET_PCT = 1.0
RES_FILE = "reserves_rev.json"
DETERMINISTIC = {"FIFO", "LP (point forecast)", "MILP + reserve 0.5", "MILP, arrival-aware"}


def perturb(jobs, sigma, seed):
    if sigma <= 0:
        return jobs
    rng = np.random.default_rng(seed)
    n_days = int(jobs["day"].max()) + 1
    n_hours = int(jobs["arrival"].max()) + 1
    F = np.exp(sigma * rng.standard_normal(n_days) - sigma ** 2 / 2)
    G = np.exp(0.5 * sigma * rng.standard_normal(n_hours) - (0.5 * sigma) ** 2 / 2)
    j = jobs.copy()
    j["work"] = j["work"].to_numpy() * F[j["day"].to_numpy()] * G[j["arrival"].to_numpy()]
    return j


def make(method, r, cp, rep):
    """method: one of the labels below; r: reserve (MO-CDE variants only)."""
    if method == "FIFO":
        return fifo
    if method == "LP (point forecast)":
        return make_lp(cp)
    if method == "MILP + reserve 0.5":
        return make_milp(cp, reserve=0.5, time_limit=60)
    if method == "MILP, arrival-aware":
        return make_milp(cp, arrival_aware=True, time_limit=60)
    if method == "MO-CDE":
        return make_mocde(cp, seed=rep, reserve=r)
    if method == "MO-CDE-AA":
        return make_mocde_aa(cp, seed=rep, reserve=r, arrival_sigma=ARRIVAL_SIGMA)
    raise ValueError(method)


def simulate(sched, dc, sim, truth, prov, jobs):
    """simulator.run plus late work (%), computed from the same finish times."""
    w = jobs["work"].to_numpy()
    orig = simulator.metrics

    def metrics(busy, finish, arrival, deadline, dc_, truth_):
        out = orig(busy, finish, arrival, deadline, dc_, truth_)
        late = (finish > deadline) | (finish < 0)
        out["late_work_pct"] = 100 * w[late].sum() / max(w.sum(), 1e-12)
        return out

    simulator.metrics = metrics
    try:
        return simulator.run(sched, dc, sim, truth, prov, jobs)
    finally:
        simulator.metrics = orig


def one(job):
    """job = (method, r, month, sigma, rep, cp, n_days)"""
    method, r, month, sigma, rep, cp, n_days = job
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=n_days, seed=rep)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    jobs = perturb(jobs, sigma, seed=10_000 * rep + 100 * month + int(round(100 * sigma)))
    prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=rep)
    t = time.time()
    m = simulate(make(method, r, cp, rep), dc, sim, truth, prov, jobs)
    m.update(method=method, reserve=r, month=month, sigma=sigma, rep=rep, carbon_price=cp,
             n_days=n_days, objective_usd_per_day=m["cost_usd_per_day"] + cp * m["co2_kg_per_day"],
             work_total=float(jobs["work"].sum()), runtime_s=time.time() - t)
    return m


KEY = ["method", "reserve", "month", "sigma", "rep", "carbon_price"]


def _run(todo, out, processes):
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(map(tuple, d[KEY].round(4).itertuples(index=False, name=None)))
    todo = [j for j in todo if (j[0], round(j[1], 4), j[2], round(j[3], 4), j[4], round(j[5], 4)) not in done]
    # slowest first, so the pool stays busy to the end
    speed = {"MILP, arrival-aware": 0, "MILP + reserve 0.5": 1, "MO-CDE-AA": 2, "MO-CDE": 3}
    todo.sort(key=lambda j: speed.get(j[0], 9))
    print(f"{len(todo)} runs to do -> {out}", flush=True)
    if not todo:
        return out
    t0 = time.time()
    with Pool(processes) as pool:
        for k, m in enumerate(pool.imap_unordered(one, todo), 1):
            pd.DataFrame([m]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            el = (time.time() - t0) / 60
            print(f"[{k}/{len(todo)}] {m['method']:<20s} r={m['reserve']:.1f} sigma={m['sigma']:.1f} "
                  f"month {m['month']:2d} rep {m['rep']}: late {m['sla_violation_pct']:5.2f}% "
                  f"(work {m['late_work_pct']:5.2f}%)  obj {m['objective_usd_per_day']:7.2f}  "
                  f"[{el:.0f} min, ~{el / k * (len(todo) - k):.0f} min left]", flush=True)
    return out


# ---------------------------------------------------------------- batches ----
def calibrate(processes=8, reps=range(3), months=range(1, 7), n_days=28, out="results_rev_calib.csv"):
    """Reserve grids on Jan-Jun: MO-CDE-AA at every sigma, MO-CDE at sigma > 0
    (its sigma = 0 calibration is the paper's, r = 0.5)."""
    cp = SimConfig().carbon_price_usd_per_kg
    todo = [("MO-CDE-AA", r, mo, s, rep, cp, n_days) for s in SIGMAS for r in GRID for rep in reps for mo in months]
    todo += [("MO-CDE", r, mo, s, rep, cp, n_days) for s in SIGMAS if s > 0 for r in GRID for rep in reps for mo in months]
    return _run(todo, out, processes)


def pick_reserves(calib="results_rev_calib.csv", target=TARGET_PCT, out=RES_FILE):
    """Smallest reserve whose one-sided 95% upper confidence bound on late jobs
    (%), over the month-level means of the calibration months, is <= target.
    (Month-level, as in the paper's statistics.) If no reserve meets the target,
    the reserve with the lowest upper bound is taken (the most reliable one)."""
    d = pd.read_csv(calib)
    res = {}
    rows = []
    for (meth, s), g in d.groupby(["method", "sigma"]):
        mo = g.groupby(["reserve", "month"]).sla_violation_pct.mean()
        st = mo.groupby("reserve").agg(["mean", "sem", "count"])
        st["ucb"] = st["mean"] + tdist.ppf(0.95, st["count"] - 1) * st["sem"]
        ok = st.index[st.ucb <= target]
        r = float(ok.min()) if len(ok) else float(st.ucb.idxmin())
        res[f"{meth}|{s:g}"] = r
        for rr, x in st.iterrows():
            rows.append(dict(method=meth, sigma=s, reserve=rr, mean=x["mean"], ucb=x["ucb"], chosen=rr == r))
    res["MO-CDE|0"] = R_OLD
    json.dump(res, open(out, "w"), indent=1)
    tab = pd.DataFrame(rows)
    print(tab.round(3).to_string(index=False))
    print("chosen:", res)
    return res


def _reserves(path=RES_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run calibrate() and pick_reserves() first")
    return json.load(open(path))


def heldout(processes=8, reps=range(5), months=range(7, 13), n_days=28, out="results_rev_heldout.csv"):
    """Held-out Jul-Dec at every sigma. Methods whose plan does not depend on the
    seed run once (rep 0) on the unperturbed trace."""
    R = _reserves()
    cp = SimConfig().carbon_price_usd_per_kg
    todo = []
    for s in SIGMAS:
        rr = [0] if s == 0 else list(reps)
        for rep in reps:
            for mo in months:
                if rep in rr:
                    todo += [(m, 0.0, mo, s, rep, cp, n_days) for m in sorted(DETERMINISTIC)]
                todo.append(("MO-CDE", R_OLD, mo, s, rep, cp, n_days))
                if s > 0 and R[f"MO-CDE|{s:g}"] != R_OLD:
                    todo.append(("MO-CDE", R[f"MO-CDE|{s:g}"], mo, s, rep, cp, n_days))
                todo.append(("MO-CDE-AA", R[f"MO-CDE-AA|{s:g}"], mo, s, rep, cp, n_days))
    return _run(todo, out, processes)


def sweep(processes=8, prices=(0.0, 0.05, 0.10, 0.20), reps=range(3), months=range(7, 13), n_days=28,
          out="results_rev_sweep.csv"):
    """Carbon price ($/kg) sweep, unperturbed: FIFO, LP, MO-CDE (r = 0.5), MO-CDE-AA."""
    R = _reserves()
    todo = []
    for cp in prices:
        for mo in months:
            todo += [("FIFO", 0.0, mo, 0.0, 0, cp, n_days), ("LP (point forecast)", 0.0, mo, 0.0, 0, cp, n_days)]
            for rep in reps:
                todo += [("MO-CDE", R_OLD, mo, 0.0, rep, cp, n_days),
                         ("MO-CDE-AA", R["MO-CDE-AA|0"], mo, 0.0, rep, cp, n_days)]
    return _run(todo, out, processes)


def smoke_test(n_days=3, month=7):
    """Quick checks before the long batches (a few minutes, one process)."""
    import sched_cde
    cp = SimConfig().carbon_price_usd_per_kg
    dc = DCConfig(pv_kwp=250)
    sim = SimConfig(n_days=n_days, seed=0)
    wl = WorkloadConfig(fixed_mean_util=0.60, flex_share=0.35)
    dc, wl, sim, truth, jobs, idx = build_real(f"2024-{month:02d}-01", dc=dc, wl=wl, sim=sim)
    print("arrival is absolute hour:", int(jobs.arrival.max()), "(days", int(jobs.day.max()) + 1, ")")

    def go(sched, j=jobs):
        prov = Provider(truth, idx, dc, sim, fixed_noise=0.08, seed=0)
        return simulate(sched, dc, sim, truth, prov, j)

    # 1. without phantoms, MO-CDE-AA must equal MO-CDE exactly
    small = dict(np_=20, gens=10)
    a = go(sched_cde.make_mocde(cp, seed=0, reserve=0.5, **small))
    b = go(make_mocde_aa(cp, seed=0, reserve=0.5, phantom=False, **small))
    same = all(np.isclose(a[k], b[k]) for k in ("cost_usd_per_day", "co2_kg_per_day", "sla_violation_pct"))
    print("MO-CDE-AA without phantoms == MO-CDE:", same, a["sla_violation_pct"], b["sla_violation_pct"])
    # 2. late work equals late jobs when FIFO misses nothing, and both are reported
    f = go(fifo)
    print(f"FIFO: late jobs {f['sla_violation_pct']:.2f}%, late work {f['late_work_pct']:.2f}%")
    # 3. one short run of every method, perturbed at sigma 0.3
    pj = perturb(jobs, 0.3, seed=7)
    print("work scaled by", round(pj.work.sum() / jobs.work.sum(), 3))
    for m, r in [("FIFO", 0), ("LP (point forecast)", 0), ("MILP + reserve 0.5", 0),
                 ("MILP, arrival-aware", 0), ("MO-CDE", 0.5), ("MO-CDE-AA", 0.2)]:
        t = time.time()
        x = go(make(m, r, cp, 0), pj)
        print(f"{m:<22s} late {x['sla_violation_pct']:6.2f}%  work {x['late_work_pct']:6.2f}%  "
              f"obj {x['cost_usd_per_day'] + cp * x['co2_kg_per_day']:7.2f}  {time.time() - t:5.1f} s")
    return same
