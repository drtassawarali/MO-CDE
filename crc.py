"""Conformal risk control for the plan-selection threshold tau.
Loss per day = true-input late-work share of the plan selected with tau.
Pick the largest tau whose monotone-envelope risk satisfies
 n/(n+1) * R_hat(tau) + B/(n+1) <= alpha   (B = 1, Angelopoulos et al. 2022/24)."""
import pickle, sys, numpy as np
CP = 0.10
L = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "calib_log.pkl", "rb"))

def select(e, tau):
    F = e["front"]; ok = F[:, 2] <= tau
    if not ok.any(): ok = F[:, 2] <= F[:, 2].min() + 1e-12
    s = F[:, 0] + CP * F[:, 1]; return e["front_true"][np.where(ok)[0][np.argmin(s[ok])]]

taus = np.round(np.arange(0, 0.61, 0.01), 2); n = len(L)
V = np.array([[select(e, t) for e in L] for t in taus])        # (tau, day, 3)
R = V[:, :, 2].mean(1); env = np.maximum.accumulate(R); C = (V[:, :, 0] + CP * V[:, :, 1]).mean(1)
pred = np.concatenate([e["front"][:, 2] for e in L]); true = np.concatenate([e["front_true"][:, 2] for e in L])
print("plans", len(pred), "corr", round(np.corrcoef(pred, true)[0, 1], 3),
      "| min predicted risk per day (median)", round(np.median([e["front"][:, 2].min() for e in L]), 4))
for t, r, c in zip(taus, R, C):
    if t in (0, .01, .02, .05, .1, .2, .3, .6): print(f"tau {t:.2f}: realised {r:.4f}  cost+co2 {c:.1f}")
for a in (0.01, 0.02, 0.03, 0.05):
    ok = (n / (n + 1)) * env + 1 / (n + 1) <= a
    print("alpha", a, "-> tau*", taus[ok].max() if ok.any() else None)
