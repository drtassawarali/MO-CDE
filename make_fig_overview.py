"""Fig. 1 of the paper: method overview (PNG 300 dpi + PDF)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig, ax = plt.subplots(figsize=(7.4, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(-2, 47); ax.axis("off")
def box(x, y, w, h, title, body, ec=GREY, fc="white", bfs=7.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec=ec, fc=fc, lw=1.1))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=bfs, color=INK2, linespacing=1.35)
def arr(x1, y1, x2, y2, ls="-", c=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=c, lw=1.0, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
box(0, 32, 17, 13, "Inputs", "irradiance,\nprices, carbon,\njob arrivals")
box(0, 13, 17, 14, "Forecaster", "quantile network:\nq10, q50, q90\nof GHI → PV", bfs=7.0)
box(21, 13, 18, 32, "Scenarios", "S = 10 per day\n\nPV: shared\ncloudiness latent\n\ninflexible load:\ncommon scaling\nfactor (σ = 8%)")
box(43, 13, 22, 32, "MO-CDE", "DE/clustered-sorted-\nbest/1\n\nobjectives: cost, CO$_2$\nand late work over\nall scenarios\n\nplans use (1 − r)\nof free capacity", ec=BLUE, fc="#eef4fc")
box(69, 24, 14, 21, "Selection", "min cost\n+ λ·CO$_2$\namong plans\nwith risk ≤ 1%")
box(86, 24, 14, 21, "Execution", "run 24 h with\nEDF queue;\nre-plan daily\nover 72 h")
box(44, -1, 42, 10, "Reserve calibration", "smallest r whose 95% upper bound on late\njobs in past months meets the target", ec=ORANGE, fc="#fdf0ea", bfs=7.0)
arr(8.5, 32, 8.5, 27.6); arr(17.6, 20, 20.4, 20); arr(17.6, 38.5, 20.4, 38.5)
arr(39.6, 29, 42.4, 29); arr(65.6, 34.5, 68.4, 34.5); arr(83.6, 34.5, 85.4, 34.5)
arr(93, 23.4, 86.8, 5.5, ls="--", c=ORANGE, rad=-0.25); arr(54, 9.6, 54, 12.4, c=ORANGE)
ax.text(93.5, 11, "realised\nlateness", fontsize=7, color=ORANGE, ha="left")
ax.text(55.2, 10.0, "r", fontsize=7.5, color=ORANGE, style="italic")
fig.savefig("figures/fig0_method_overview.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/fig0_method_overview.pdf", bbox_inches="tight")
