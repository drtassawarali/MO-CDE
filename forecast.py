"""Evolutionary deep quantile forecasters (PREP-style: network weights are
optimised by DE/clustered-sorted-best/1 instead of back-propagation).

Network: inputs -> tanh hidden layers -> 3 non-crossing quantiles
(q10, q50, q90): q50 is a linear head, q10 = q50 - softplus(a),
q90 = q50 + softplus(b), so quantiles never cross (as in Q-CoDE).
Fitness: mean pinball loss over the three quantile levels.
"""
import numpy as np
import pandas as pd

from cde import ClusteredDE

TAUS = np.array([0.1, 0.5, 0.9])


class QuantileNet:
    def __init__(self, n_in, hidden=(12, 8)):
        self.sizes = [n_in, *hidden, 3]
        self.shapes = [(a, b) for a, b in zip(self.sizes[:-1], self.sizes[1:])]
        self.n_params = sum(a * b + b for a, b in self.shapes)

    def forward(self, theta, X):
        """theta: (P, n_params) batch of networks; X: (N, n_in) -> (P, N, 3)."""
        theta = np.atleast_2d(theta)
        h = np.broadcast_to(X, (len(theta), *X.shape))
        o = 0
        for li, (a, b) in enumerate(self.shapes):
            W = theta[:, o:o + a * b].reshape(-1, a, b); o += a * b
            c = theta[:, o:o + b][:, None, :]; o += b
            h = np.einsum("pna,pab->pnb", h, W) + c
            if li < len(self.shapes) - 1:
                h = np.tanh(h)
        med = h[..., 0]
        lo = med - np.logaddexp(0, h[..., 1])
        hi = med + np.logaddexp(0, h[..., 2])
        return np.stack([lo, med, hi], -1)


def pinball(y, q):
    """y: (N,), q: (P, N, 3) -> (P,) mean pinball loss."""
    d = y[None, :, None] - q
    return np.maximum(TAUS * d, (TAUS - 1) * d).mean(axis=(1, 2))


def train_evolutionary(X, y, hidden=(12, 8), np_=60, gens=400, batch=8000, seed=0,
                       log_every=0):
    """Train a QuantileNet with DE/clustered-sorted-best/1 on pinball loss."""
    rng = np.random.default_rng(seed)
    net = QuantileNet(X.shape[1], hidden)
    sub = rng.choice(len(X), min(batch, len(X)), replace=False)
    Xs, ys = X[sub], y[sub]
    f = lambda th: pinball(ys, net.forward(th, Xs))
    bounds = np.tile([-2.0, 2.0], (net.n_params, 1))
    cb = None
    if log_every:
        cb = lambda de, g: (g % log_every == 0) and print(f"  gen {g}: pinball {de.best_value():.4f}")
    de = ClusteredDE(f, bounds, np_=np_, seed=seed).run(max_gen=gens, callback=cb)
    theta, loss = de.best()
    return net, theta, de


def finetune(net, theta, X, y, epochs=60, lr=3e-3, batch=512, seed=0):
    """Deep-learning stage (PREP: 'pre-optimised weights are provided to
    the network'): start from the DE weights and continue with Adam on the
    same pinball loss. Returns the fine-tuned parameter vector."""
    import torch
    torch.manual_seed(seed)
    th = torch.tensor(np.asarray(theta, np.float64).copy(), requires_grad=True)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    taus = torch.tensor(TAUS)
    opt = torch.optim.Adam([th], lr=lr)

    def fwd(xb):
        h, o = xb, 0
        for li, (a, b) in enumerate(net.shapes):
            W = th[o:o + a * b].reshape(a, b); o += a * b
            c = th[o:o + b]; o += b
            h = h @ W + c
            if li < len(net.shapes) - 1:
                h = torch.tanh(h)
        med = h[:, 0]
        return torch.stack([med - torch.nn.functional.softplus(h[:, 1]), med,
                            med + torch.nn.functional.softplus(h[:, 2])], -1)

    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            d = yt[idx, None] - fwd(Xt[idx])
            loss = torch.maximum(taus * d, (taus - 1) * d).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return th.detach().numpy()


def train_hybrid(X, y, hidden=(12, 8), de_gens=400, ft_epochs=60, seed=0, **kw):
    """CDE-QNN: clustered-DE weight search, then gradient fine-tuning."""
    net, theta_de, de = train_evolutionary(X, y, hidden=hidden, gens=de_gens, seed=seed, **kw)
    theta = finetune(net, theta_de, X, y, epochs=ft_epochs, seed=seed)
    return net, theta, theta_de


def train_backprop_only(X, y, hidden=(12, 8), ft_epochs=60, seed=0):
    """Ablation: same network, random init, gradient training only."""
    net = QuantileNet(X.shape[1], hidden)
    rng = np.random.default_rng(seed)
    theta0 = rng.normal(0, 0.3, net.n_params)
    return net, finetune(net, theta0, X, y, epochs=ft_epochs, seed=seed)


# ----------------------------------------------------------- PV features
def pv_dataset(irr, cs, leads=(0, 1, 2)):
    """Day-ahead GHI dataset. Issue time = 00:00 of day d; target hours on
    day d + lead. Uses only information from day d-1 and earlier.

    Features: hour sin/cos, day-of-year sin/cos, clear-sky GHI (target hour),
    GHI at the same hour on day d-1, clearness index of day d-1, lead.
    Target: GHI / 1000. Only hours with clear-sky GHI > 20 W/m2 are kept.
    """
    ghi = irr["ghi"].to_numpy() / 1000
    csg = cs["ghi"].to_numpy() / 1000
    n_days = len(ghi) // 24
    G = ghi[:n_days * 24].reshape(n_days, 24)
    C = csg[:n_days * 24].reshape(n_days, 24)
    kt = G.sum(1) / np.maximum(C.sum(1), 1e-6)
    doy = irr.index[::24][:n_days].dayofyear.to_numpy()
    rows, ys, keys = [], [], []
    hrs = np.arange(24)
    for d in range(1, n_days):
        for L in leads:
            t = d + L
            if t >= n_days:
                continue
            ang = 2 * np.pi * doy[t] / 366
            feat = np.c_[np.sin(2 * np.pi * hrs / 24), np.cos(2 * np.pi * hrs / 24),
                         np.full(24, np.sin(ang)), np.full(24, np.cos(ang)),
                         C[t], G[d - 1], np.full(24, kt[d - 1]), np.full(24, L / 2)]
            keep = C[t] > 0.02
            rows.append(feat[keep]); ys.append(G[t][keep])
            keys.append(np.c_[np.full(keep.sum(), d), np.full(keep.sum(), L), hrs[keep]])
    return np.vstack(rows), np.concatenate(ys), np.vstack(keys)


def coverage_report(y, q):
    q = q.reshape(-1, 3)
    return {"pinball": float(pinball(y, q[None])[0]),
            "mae_median": float(np.abs(y - q[:, 1]).mean()),
            "picp80": float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()),
            "width80": float((q[:, 2] - q[:, 0]).mean())}
