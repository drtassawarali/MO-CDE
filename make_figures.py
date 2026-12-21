"""Manuscript figures (PNG 300 dpi + PDF) from the result CSVs.
Usage: python make_figures.py  -> figures/*.png, figures/*.pdf
Palette: validated categorical slots (blue = ours, orange = LP, aqua = 3rd);
context series in neutral grey; values in text ink, never series colour.
"""
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, GREY_L, INK, INK2 = "#8a8985", "#c9c8c3", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececea",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    fig.savefig(f"figures/{name}.pdf")
    plt.close(fig)


MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ---------------------------------------------------------------- Fig 1
# Held-out months: late jobs by month, three planners side by side
t = pd.read_csv("results_test_m07-12.csv")
sel = {"LP (point forecast)": ("LP", ORANGE), "LP + reserve 0.5": ("LP + 50% reserve", AQUA),
       "MO-CDE, target 1% (r=0.5)": ("MO-CDE (ours)", BLUE)}
g = t[t.method.isin(sel)].groupby(["month", "method"]).sla_violation_pct.agg(["mean", "std"]).reset_index()
months = sorted(g.month.unique())
fig, ax = plt.subplots(figsize=(6.8, 2.8))
w = 0.26
for k, (m, (lab, col)) in enumerate(sel.items()):
    d = g[g.method == m].set_index("month").loc[months]
    x = np.arange(len(months)) + (k - 1) * w
    ax.bar(x, d["mean"], width=w - 0.03, color=col, label=lab, edgecolor="white", linewidth=0.8)
    ax.errorbar(x, d["mean"], yerr=d["std"], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.5)
ax.set_xticks(np.arange(len(months)), [MON[m - 1] for m in months])
ax.set_ylabel("Flexible jobs finished late (%)")
ax.legend(ncol=3, loc="upper right", fontsize=8)
ax.set_ylim(0, max(g["mean"] + g["std"].fillna(0)) * 1.18)
save(fig, "fig1_late_by_month")

# ---------------------------------------------------------------- Fig 2
# Trade-off: cost+carbon vs late jobs, method means with seed spread
order = ["FIFO", "Greedy carbon", "LP (point forecast)", "LP + reserve 0.5",
         "MO-CDE, target 3% (r=0.3)", "MO-CDE, target 1% (r=0.5)", "LP oracle (true inputs)"]
lab = {"FIFO": "FIFO", "Greedy carbon": "Greedy carbon", "LP (point forecast)": "LP",
       "LP + reserve 0.5": "LP + 50% reserve", "MO-CDE, target 3% (r=0.3)": "MO-CDE, 3% target",
       "MO-CDE, target 1% (r=0.5)": "MO-CDE, 1% target", "LP oracle (true inputs)": "LP oracle (perfect inputs)"}
col = {m: GREY for m in order}
col.update({"LP (point forecast)": ORANGE, "LP + reserve 0.5": ORANGE,
            "MO-CDE, target 3% (r=0.3)": BLUE, "MO-CDE, target 1% (r=0.5)": BLUE})
mk = {m: "o" for m in order}
mk.update({"LP + reserve 0.5": "s", "MO-CDE, target 3% (r=0.3)": "s", "LP oracle (true inputs)": "D"})
base = t[t.method == "LP (point forecast)"].set_index(["month", "seed"]).objective_usd_per_day
t2 = t.set_index(["month", "seed"]).copy()
t2["dobj"] = t2.objective_usd_per_day - base.reindex(t2.index).values
s = t2.groupby("method")[["dobj", "sla_violation_pct"]].agg(["mean", "sem"])
fig, ax = plt.subplots(figsize=(5.4, 3.6))
off = {"FIFO": (8, 0), "Greedy carbon": (-10, 0), "LP (point forecast)": (0, -14),
       "LP + reserve 0.5": (10, 0), "MO-CDE, target 3% (r=0.3)": (0, -14),
       "MO-CDE, target 1% (r=0.5)": (12, 10), "LP oracle (true inputs)": (10, 0)}
for m in order:
    x, y = s.loc[m, ("sla_violation_pct", "mean")], s.loc[m, ("dobj", "mean")]
    ax.errorbar(x, y, xerr=1.96 * s.loc[m, ("sla_violation_pct", "sem")],
                yerr=1.96 * s.loc[m, ("dobj", "sem")], fmt=mk[m], ms=8,
                color=col[m], mec="white", mew=1.2, ecolor=GREY, elinewidth=0.8, capsize=2, zorder=3)
    dx, dy = off[m]
    ha = "right" if dx < 0 else ("left" if dx > 0 else "center")
    ax.annotate(lab[m], (x, y), xytext=off[m], textcoords="offset points", ha=ha,
                va="center", fontsize=8, color=INK)
ax.axhline(0, color=GREY, lw=0.8, ls="--")
ax.set_xlabel("Flexible jobs finished late (%)")
ax.set_ylabel("Cost + carbon vs LP (\\$/day)")
ax.set_xlim(-2, 30)
save(fig, "fig2_tradeoff")

# ---------------------------------------------------------------- Fig 3
# Reserve calibration: late jobs and cost vs reserve (two panels, one axis each)
a = pd.read_csv("results_reserve_m01-06.csv")
a0 = a[a.reserve == 0].set_index(["month", "seed"]).objective_usd_per_day
a = a.set_index(["month", "seed"]); a["dobj"] = a.objective_usd_per_day - a0.reindex(a.index).values
a = a.reset_index()
r = a.groupby("reserve").agg(late=("sla_violation_pct", "mean"), late_sem=("sla_violation_pct", "sem"),
                              obj=("dobj", "mean"), obj_sem=("dobj", "sem"))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
ax1.plot(r.index * 100, r.late, color=BLUE, lw=2, marker="o", ms=5, mec="white")
ax1.fill_between(r.index * 100, r.late - 1.96 * r.late_sem, r.late + 1.96 * r.late_sem, color=BLUE, alpha=0.15, lw=0)
ax1.axhline(1, color=GREY, lw=1, ls="--")
ax1.text(1, 1.25, "1% target", color=INK2, fontsize=8)
ax1.set_xlabel("Capacity reserve (%)"); ax1.set_ylabel("Jobs late (%)")
ax1.set_title("(a)", loc="left", color=INK)
ax2.plot(r.index * 100, r.obj, color=BLUE, lw=2, marker="o", ms=5, mec="white")
ax2.fill_between(r.index * 100, r.obj - 1.96 * r.obj_sem, r.obj + 1.96 * r.obj_sem, color=BLUE, alpha=0.15, lw=0)
ax2.set_xlabel("Capacity reserve (%)"); ax2.set_ylabel("Change vs no reserve (\\$/day)")
ax2.axhline(0, color=GREY, lw=0.8, ls="--")
ax2.set_title("(b)", loc="left", color=INK)
fig.tight_layout()
save(fig, "fig3_reserve_calibration")

# ---------------------------------------------------------------- Fig 4
# Ablation: late jobs by variant (horizontal bars, ours highlighted)
ab = pd.read_csv("results_ablation.csv")
cl = pd.concat([ab[ab.method.isin(["MO-CDE (full)", "w/o clustering (MO-DE)"])],
                pd.read_csv("results_cluster_ablation.csv")])
dn = pd.read_csv("results_denn.csv")
rows = [("MO-CDE (proposed)", cl[cl.method == "MO-CDE (full)"].sla_violation_pct, BLUE),
        ("Three-cluster-best form", dn.sla_violation_pct, GREY),
        ("Same DE without clustering", cl[cl.method == "w/o clustering (MO-DE)"].sla_violation_pct, GREY),
        ("NSGA-II", ab[ab.method == "NSGA-II"].sla_violation_pct, GREY),
        ("Point forecast, no scenarios", ab[ab.method == "w/o scenarios (point forecast)"].sla_violation_pct, GREY),
        ("CC-LP (eps 0.10) + 50% reserve", ab[ab.method == "CC-LP eps=0.10 + reserve 0.5"].sla_violation_pct, GREY),
        ("CC-LP (eps 0.10)", ab[ab.method == "CC-LP eps=0.10"].sla_violation_pct, GREY)]
fig, ax = plt.subplots(figsize=(5.6, 2.9))
for i, (name, v, c) in enumerate(rows[::-1]):
    ax.barh(i, v.mean(), height=0.62, color=c, edgecolor="white")
    ax.errorbar(v.mean(), i, xerr=1.96 * v.sem(), fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.5)
    ax.text(v.mean() + 1.96 * v.sem() + 0.25, i, f"{v.mean():.2f}%", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(rows)), [r_[0] for r_ in rows[::-1]])
ax.set_xlabel("Flexible jobs finished late (%)")
ax.grid(axis="y", visible=False)
save(fig, "fig4_ablation")

# ---------------------------------------------------------------- Fig 5
# One planning day's Pareto front (predicted risk vs cost + carbon), coloured by CO2
L = pickle.load(open("calib_log.pkl", "rb"))
e = max(L, key=lambda e: np.ptp(e["front"][:, 2]) if len(e["front"]) > 20 else 0)
F = e["front"]; obj = F[:, 0] + 0.10 * F[:, 1]
fig, ax = plt.subplots(figsize=(4.8, 3.2))
sc = ax.scatter(100 * F[:, 2], obj, c=F[:, 1], cmap="Blues", s=26, edgecolor=GREY, linewidth=0.4)
cb = fig.colorbar(sc, ax=ax); cb.set_label("Expected CO$_2$ (kg)", color=INK2); cb.outline.set_visible(False)
i = np.argmin(np.where(F[:, 2] <= max(0.01, F[:, 2].min() + 1e-12), obj, np.inf))
ax.scatter(100 * F[i, 2], obj[i], s=90, facecolor="none", edgecolor=ORANGE, linewidth=1.8, zorder=3)
ax.annotate("selected: lowest predicted risk", (100 * F[i, 2], obj[i]), xytext=(14, -4),
            textcoords="offset points", fontsize=8, color=INK, va="center")
ax.margins(y=0.08)
ax.set_xlabel("Predicted late work (%)"); ax.set_ylabel("Expected cost + carbon (\\$, 72 h)")
save(fig, "fig5_pareto_front")
print("figures written:", sorted(os.listdir("figures")))

# ---------------------------------------------------------------- Fig 6
# Robustness: (a) Frankfurt held-out trade-off, (b) late jobs by deadline-slack mix
t = pd.read_csv("results_test_m07-12_de.csv")
order = ["FIFO", "Greedy carbon", "LP (point forecast)", "LP + reserve 0.7",
         "MO-CDE, target 3% (r=0.6)", "MO-CDE, target 1% (r=0.7)", "LP oracle (true inputs)"]
lab = {"FIFO": "FIFO", "Greedy carbon": "Greedy carbon", "LP (point forecast)": "LP",
       "LP + reserve 0.7": "LP + 70% reserve", "MO-CDE, target 3% (r=0.6)": "MO-CDE, 3% target",
       "MO-CDE, target 1% (r=0.7)": "MO-CDE, 1% target", "LP oracle (true inputs)": "LP oracle"}
col = {m: GREY for m in order}
col.update({"LP (point forecast)": ORANGE, "LP + reserve 0.7": ORANGE,
            "MO-CDE, target 3% (r=0.6)": BLUE, "MO-CDE, target 1% (r=0.7)": BLUE})
mk = {m: "o" for m in order}
mk.update({"LP + reserve 0.7": "s", "MO-CDE, target 3% (r=0.6)": "s", "LP oracle (true inputs)": "D"})
base = t[t.method == "LP (point forecast)"].set_index(["month", "seed"]).objective_usd_per_day
t2 = t.set_index(["month", "seed"]).copy()
t2["dobj"] = t2.objective_usd_per_day - base.reindex(t2.index).values
s = t2.groupby("method")[["dobj", "sla_violation_pct"]].agg(["mean", "sem"])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1.05, 1]})
off = {"FIFO": (-10, 6), "Greedy carbon": (-10, 0), "LP (point forecast)": (0, -14),
       "LP + reserve 0.7": (10, 4), "MO-CDE, target 3% (r=0.6)": (10, -8),
       "MO-CDE, target 1% (r=0.7)": (10, 6), "LP oracle (true inputs)": (10, 0)}
for m in order:
    x, y = s.loc[m, ("sla_violation_pct", "mean")], s.loc[m, ("dobj", "mean")]
    ax.errorbar(x, y, xerr=1.96 * s.loc[m, ("sla_violation_pct", "sem")],
                yerr=1.96 * s.loc[m, ("dobj", "sem")], fmt=mk[m], ms=8,
                color=col[m], mec="white", mew=1.2, ecolor=GREY, elinewidth=0.8, capsize=2, zorder=3)
    dx, dy = off[m]
    ax.annotate(lab[m], (x, y), xytext=off[m], textcoords="offset points",
                ha="right" if dx < 0 else ("left" if dx > 0 else "center"), va="center", fontsize=8, color=INK)
ax.axhline(0, color=GREY, lw=0.8, ls="--")
ax.set_xlabel("Flexible jobs finished late (%)")
ax.set_ylabel("Cost + carbon vs LP (\\$/day)")
ax.set_xlim(-3, 28)

a = pd.read_csv("results_slack.csv")
b = pd.read_csv("results_slack_recal.csv")
best = {"looser": 0.2, "tighter": 0.7, "urgent-heavy": 0.7}
mixes = ["looser", "tighter", "urgent-heavy"]
mixlab = {"looser": "Looser\n(8–48 h)", "tighter": "Tighter\n(2–24 h)", "urgent-heavy": "Urgent-heavy\n(70% at 4 h)"}
series = [("LP", ORANGE, lambda x: a[(a["mix"] == x) & (a.method == "LP (point forecast)")].sla_violation_pct),
          ("MO-CDE, 50% reserve", BLUE, lambda x: a[(a["mix"] == x) & (a.method == "MO-CDE (r=0.5)")].sla_violation_pct),
          ("MO-CDE, re-calibrated", AQUA, lambda x: b[(b["mix"] == x) & (b.reserve == best[x])].sla_violation_pct)]
w = 0.26
for k, (name, c, f) in enumerate(series):
    v = [f(x) for x in mixes]
    xs = np.arange(len(mixes)) + (k - 1) * w
    ax_ = bx.bar(xs, [u.mean() for u in v], width=w - 0.03, color=c, label=name, edgecolor="white", linewidth=0.8)
    bx.errorbar(xs, [u.mean() for u in v], yerr=[1.96 * u.sem() for u in v], fmt="none", ecolor=INK2,
                elinewidth=0.7, capsize=1.5)
for i, x in enumerate(mixes):
    r = best[x]
    u = b[(b['mix'] == x) & (b.reserve == r)].sla_violation_pct
    bx.annotate(f"r = {int(r * 100)}%", (i + w - 0.11, u.mean() + 1.96 * u.sem()),
                xytext=(0, 6), textcoords="offset points", ha="left", fontsize=7.5, color=INK2)
bx.set_xticks(np.arange(len(mixes)), [mixlab[x] for x in mixes])
bx.set_ylabel("Flexible jobs finished late (%)")
bx.set_title("(b) Deadline-slack mix, Sacramento", loc="left", color=INK)
ax.set_title("(a) Frankfurt, held-out Jul–Dec 2024", loc="left", color=INK)
bx.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
bx.set_ylim(0, 29)
fig.tight_layout()
save(fig, "fig6_robustness")
