"""Compare baselines with and without server power-down across PV sizes."""
import sys
import pandas as pd
import simulator
from config import DCConfig, SimConfig
from data import build_inputs
from schedulers import fifo, greedy_carbon, make_lp

def sweep(seeds=(0,), kwps=(250, 500, 750), modes=(False, True)):
    rows = []
    for seed in seeds:
        for pd_on in modes:
            for kwp in kwps:
                dc, wl, sim, truth, fc, jobs = build_inputs(
                    dc=DCConfig(pv_kwp=kwp, power_down=pd_on), sim=SimConfig(seed=seed))
                lp = make_lp(sim.carbon_price_usd_per_kg)
                scheds = {"FIFO": (fifo, fc), "Greedy": (greedy_carbon, fc),
                          "LP": (lp, fc), "Oracle": (lp, truth)}
                res = {n: simulator.run(s, dc, sim, truth, f, jobs) for n, (s, f) in scheds.items()}
                b = res["FIFO"]
                for n, r in res.items():
                    rows.append(dict(seed=seed, power_down=pd_on, pv_kwp=kwp, sched=n,
                        energy_mwh=r["energy_kwh_total"] / 1000,
                        cost_day=r["cost_usd_per_day"], co2_day=r["co2_kg_per_day"],
                        cost_sav=100 * (1 - r["cost_usd_per_day"] / b["cost_usd_per_day"]),
                        co2_sav=100 * (1 - r["co2_kg_per_day"] / b["co2_kg_per_day"]),
                        pv_self=r["pv_self_consumption_pct"], sla=r["sla_violation_pct"],
                        unfinished=r["unfinished_jobs"]))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    seeds = tuple(int(s) for s in sys.argv[1:]) or (0,)
    df = sweep(seeds)
    df.to_csv("results_sweep_pv.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["power_down", "pv_kwp", "sched"], sort=False).mean(numeric_only=True)
            .drop(columns="seed").round(2).to_string())
