"""Smallest reserve whose one-sided 95% upper confidence bound on late % meets each target.
Usage: python calibrate.py <results_reserve csv>  -> prints 'R1 R3'"""
import sys

import pandas as pd
from scipy.stats import t

d = pd.read_csv(sys.argv[1])
g = d.groupby("reserve").sla_violation_pct.agg(["mean", "sem", "count"])
g["ucb"] = g["mean"] + t.ppf(0.95, g["count"] - 1) * g["sem"]
print(g.round(3), file=sys.stderr)
pick = lambda target: g.index[g.ucb <= target].min() if (g.ucb <= target).any() else g.index.max()
print(pick(1.0), pick(3.0))
