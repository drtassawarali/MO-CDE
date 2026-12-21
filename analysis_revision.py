"""Analysis of the revision runs: summary tables, paired month-level tests (Holm)
and the robustness figure. Run from the paperA_revision folder:
    python analysis_revision.py
Reads results_rev_heldout.csv and results_rev_sweep.csv; writes into revision_outputs/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "revision_outputs"
OUT.mkdir(exist_ok=True)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(1, run)
    return adj


def label(df):
    return df.method + np.where(df.method.str.startswith("MO-CDE"), " r=" + df.reserve.astype(str), "")


h = pd.read_csv(HERE / "results_rev_heldout.csv")
sw = pd.read_csv(HERE / "results_rev_sweep.csv")
h["label"] = label(h)
sw["label"] = label(sw)
cols = ["sla_violation_pct", "late_work_pct", "objective_usd_per_day", "cost_usd_per_day", "co2_kg_per_day"]
mo = h.groupby(["sigma", "label", "month"])[cols].mean()          # seeds averaged within month
tab = mo.groupby(["sigma", "label"]).mean()
tab.round(3).to_csv(OUT / "summary_heldout_rev.csv")

mm = mo.reset_index()
rows = []
for s in (0.0, 0.1, 0.2, 0.3):
    labs = mm[mm.sigma == s].label.unique()
    aa = [l for l in labs if l.startswith("MO-CDE-AA")][0]
    for ref in (aa, "MO-CDE r=0.5"):
        A = mm[(mm.sigma == s) & (mm.label == ref)].set_index("month")
        vss = ["FIFO", "LP (point forecast)", "MILP + reserve 0.5", "MILP, arrival-aware", "MO-CDE r=0.5"] \
            if ref == aa else ["MILP, arrival-aware"]
        for vs in vss:
            B = mm[(mm.sigma == s) & (mm.label == vs)].set_index("month")
            for k, col in (("late", "sla_violation_pct"), ("obj", "objective_usd_per_day")):
                d = (A[col] - B[col]).values
                ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
                rows.append(dict(sigma=s, ref=ref, vs=vs, metric=k, diff=d.mean(), lo=ci[0], hi=ci[1],
                                 p=stats.ttest_rel(A[col], B[col]).pvalue, lower=int((d < 0).sum())))
T = pd.DataFrame(rows)
T["p_holm"] = holm(T.p.fillna(1))
T.round(4).to_csv(OUT / "paired_tests_rev.csv", index=False)

smo = sw.groupby(["carbon_price", "label", "month"])[cols[:1] + cols[2:]].mean()
stab = smo.groupby(["carbon_price", "label"]).mean()
f = stab.xs("FIFO", level="label").objective_usd_per_day
stab["save_vs_FIFO"] = stab.objective_usd_per_day - f.reindex(stab.index.get_level_values(0)).values
stab.round(3).to_csv(OUT / "summary_sweep_rev.csv")

# ---- figure (page width 7.2 in) ----
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight"})
names = {"FIFO": "FIFO (run on arrival)", "LP (point forecast)": "LP", "MILP + reserve 0.5": "MILP + reserve",
         "MILP, arrival-aware": "MILP, arrival-aware", "MO-CDE r=0.5": "MO-CDE (reserve 0.5)",
         "MO-CDE-AA": "MO-CDE, arrival-aware"}
colors = {"FIFO": "#4D4D4D", "LP (point forecast)": "#9E9E9E", "MILP + reserve 0.5": "#7FA7C9",
          "MILP, arrival-aware": "#1F5F99", "MO-CDE r=0.5": "#C77C2E", "MO-CDE-AA": "#B2182B"}
marks = {"FIFO": "s", "LP (point forecast)": "v", "MILP + reserve 0.5": "D", "MILP, arrival-aware": "o",
         "MO-CDE r=0.5": "^", "MO-CDE-AA": "P"}
order = ["LP (point forecast)", "MILP + reserve 0.5", "MO-CDE-AA", "MO-CDE r=0.5", "MILP, arrival-aware", "FIFO"]
h["grp"] = h.label.where(~h.label.str.startswith("MO-CDE-AA"), "MO-CDE-AA")
g = h.groupby(["sigma", "grp", "month"]).sla_violation_pct.mean().groupby(["sigma", "grp"]).agg(["mean", "std"]).reset_index()
sv = stab.reset_index()
sv["grp"] = sv.label.where(~sv.label.str.startswith("MO-CDE-AA"), "MO-CDE-AA")

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
hs = []
for k in order:
    d = g[g.grp == k]
    off = {"FIFO": -0.006, "MILP, arrival-aware": -0.003, "MO-CDE r=0.5": 0.003, "MO-CDE-AA": 0.006}.get(k, 0)
    hs.append(a.errorbar(d.sigma + off, d["mean"], yerr=d["std"], color=colors[k], marker=marks[k], ms=4.5,
                         lw=2.2 if k == "MO-CDE-AA" else 1.2, capsize=2, elinewidth=0.8))
a.set_xlabel("Arrival perturbation (log-sd σ)"); a.set_ylabel("Jobs finished late (%)")
a.set_xticks([0, 0.1, 0.2, 0.3]); a.margins(0.04); a.set_ylim(bottom=-1.5)
a.set_title("Lateness rises with arrival variability", loc="left")
a.text(0.02, 0.97, "↓ lower = better", transform=a.transAxes, ha="left", va="top", fontsize=8, color="#6B6B6B")
for k in ["LP (point forecast)", "MO-CDE r=0.5", "MO-CDE-AA"]:
    d = sv[sv.grp == k]
    b.plot(d.carbon_price * 1000, -d.save_vs_FIFO, color=colors[k], marker=marks[k], ms=4.5,
           lw=2.2 if k == "MO-CDE-AA" else 1.2)
b.axhline(0, color="#4D4D4D", lw=0.8, ls="--")
b.text(200, 0.08, "FIFO", ha="right", va="bottom", fontsize=7, color="#4D4D4D")
b.set_xlabel("Carbon price (\\$/t CO₂)"); b.set_ylabel("Saving vs FIFO (\\$/day)")
b.set_xticks([0, 50, 100, 200]); b.set_ylim(-0.2, 3.2)
b.set_title("Shifting saves under \\$3/day", loc="left")
for ax, l in ((a, "a"), (b, "b")):
    ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="left", va="bottom")
fig.legend(handles=hs[::-1], labels=[names[k] for k in order[::-1]], loc="lower center", ncol=3,
           bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(bottom=0.33)
fig.savefig(OUT / "fig_arrivals_robustness.png")
print(tab.sla_violation_pct.unstack(0).round(2))
print("written to", OUT)
