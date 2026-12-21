"""Rolling reserve calibration (paper Section 5.3).

For each held-out month m (July-December), the reserve is the smallest r whose one-sided 95%
upper confidence bound on the share of late jobs, over months m-3..m-1, meets the target.
The month is then scored with that r. Uses the reserve grid run over all of 2024 with the
risk-tolerance selection rule (RISK_TOL=0.01): results_reserve_m01-12_tol0.01.csv.
LP figures for the paired comparison come from results_test_m07-12.csv.
Usage: python rolling_calibration.py [target_pct]      -> results_rolling_tol.csv
"""
import sys

import pandas as pd
from scipy.stats import t as tdist, wilcoxon

TARGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
g = pd.read_csv("results_reserve_m01-12_tol0.01.csv")
lp = pd.read_csv("results_test_m07-12.csv")
lp = lp[lp.method == "LP (point forecast)"].set_index(["month", "seed"])
rows = []
for m in range(7, 13):
    past = g[g.month.isin([m - 3, m - 2, m - 1])].groupby("reserve").sla_violation_pct.agg(["mean", "sem", "count"])
    past["ucb"] = past["mean"] + tdist.ppf(0.95, past["count"] - 1) * past["sem"]
    ok = past.index[past.ucb <= TARGET]
    r = ok.min() if len(ok) else past.index.max()
    for _, x in g[(g.month == m) & (g.reserve == r)].iterrows():
        b = lp.loc[(m, x.seed)]
        rows.append(dict(month=m, seed=int(x.seed), r=r, late=x.sla_violation_pct, obj=x.objective_usd_per_day,
                         lp_obj=b.objective_usd_per_day, lp_late=b.sla_violation_pct,
                         d=x.objective_usd_per_day - b.objective_usd_per_day))
out = pd.DataFrame(rows)
out.to_csv("results_rolling_tol.csv", index=False)
print(out.groupby("month")[["r", "late", "d"]].mean().round(3))
print(f"mean late {out.late.mean():.2f}%  mean d vs LP {out.d.mean():+.2f} $/day  p = {wilcoxon(out.d).pvalue:.2f}")
