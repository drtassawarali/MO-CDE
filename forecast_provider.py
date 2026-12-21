"""Forecasts issued at 00:00 of each simulated day for the next L hours.

PV        : CDE-QNN quantiles (q10/q50/q90 of GHI), converted to PV power by
            scaling clear-sky PV; S scenarios drawn with one cloudiness
            latent per (day, lead) so errors persist across hours.
fixed     : seasonal-naive (same hour, previous day) with multiplicative
            scenario noise.                                  [interim]
carbon    : persistence (same hour, previous day).          [interim]
price     : day d known (day-ahead market cleared on d-1); later hours
            persistence of day d.
Point forecasts given to the LP and greedy baselines: q50 PV, and the same
fixed / carbon / price forecasts.
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import norm

from data_real import TZ, clearsky, nsrdb, pv_power
from forecast import pv_dataset


def _quantile_draw(q, u):
    """Piecewise-linear inverse CDF through (0.1,q10),(0.5,q50),(0.9,q90)."""
    q10, q50, q90 = q[..., 0], q[..., 1], q[..., 2]
    lo = q10 + (u - 0.1) / 0.4 * (q50 - q10)
    hi = q50 + (u - 0.5) / 0.4 * (q90 - q50)
    return np.where(u < 0.5, lo, hi)


class Provider:
    def __init__(self, truth, idx, dc, sim, model_path=None, n_scen=10,
                 fixed_noise=0.05, seed=0, log_truth=False):
        self.log_truth = log_truth
        self.truth, self.idx, self.dc, self.sim = truth, idx, dc, sim
        self.S, self.rng = n_scen, np.random.default_rng(seed)
        self.fixed_noise = fixed_noise
        if model_path is None:
            from data_real import REGION
            model_path = "pv_qnn.pkl" if REGION == "caiso" else f"pv_qnn_{REGION}.pkl"
        d = pickle.load(open(model_path, "rb"))
        net, theta = d["net"], d["theta"]
        # one extra day before the window for the persistence features
        start = idx[0] - pd.Timedelta(days=1)
        end = idx[-1] + pd.Timedelta(days=3)
        irr = nsrdb((start.year, idx[0].year, end.year))
        rng_idx = pd.date_range(start, end, freq="h", tz=TZ)
        irr = irr.reindex(rng_idx).ffill()
        cs = clearsky(irr.index)
        X, y, keys = pv_dataset(irr, cs)
        q = net.forward(theta, X)[0] * 1000                    # GHI quantiles W/m2
        # clear-sky PV for every hour (power if irradiance were clear sky)
        csdf = pd.DataFrame({"ghi": cs.ghi, "dni": cs.dni, "dhi": cs.dhi,
                             "temp_air": 10.0, "wind_speed": 2.0}, index=cs.index)
        pv_clear = pv_power(csdf, dc)
        ratio = np.clip(q / np.maximum(cs["ghi"].to_numpy()[keys[:, 0] * 24 + keys[:, 1] * 24 + keys[:, 2], None], 1.0), 0, 1.15)
        self.q = {}                                            # (issue day d, lead, hour) -> PV quantiles
        for (d_, L_, h_), r in zip(keys, ratio):
            t = (d_ + L_) * 24 + h_
            self.q[(int(d_) - 1, int(L_), int(h_))] = np.sort(r) * pv_clear[t]

    def __call__(self, d, t0, t1):
        L = t1 - t0
        tr = self.truth
        hrs = np.arange(L)
        lead, hour = hrs // 24, hrs % 24
        Q = np.array([self.q.get((d, int(l), int(h)), np.zeros(3)) for l, h in zip(lead, hour)])
        # scenarios: one standard-normal cloud latent per (scenario, lead)
        z = self.rng.standard_normal((self.S, 3))
        u = np.clip(norm.cdf(z[:, lead] + 0.3 * self.rng.standard_normal((self.S, L))), 0.02, 0.98)
        pv_s = np.clip(_quantile_draw(Q[None], u), 0, None)
        # previous-day persistence for fixed load and carbon
        prev = np.arange(t0 - 24, t0) if t0 >= 24 else np.arange(t0, t0 + 24)
        rep = lambda a: np.resize(a[prev], L)
        fixed = rep(tr["fixed"])
        carbon = rep(tr["carbon"])
        price = np.r_[tr["price"][t0:t0 + 24], np.resize(tr["price"][t0:t0 + 24], L - 24)][:L]
        if self.fixed_noise == "bootstrap":
            # empirical day-ahead errors of the persistence forecast, resampled as
            # whole-day profiles from days before t0 (keeps their hourly shape)
            hist = np.arange(24, max(t0, 48))
            ratio = tr["fixed"][hist] / tr["fixed"][hist - 24]
            n_days_hist = len(ratio) // 24
            if n_days_hist >= 1:
                prof = ratio[-n_days_hist * 24:].reshape(n_days_hist, 24)
                pick = self.rng.integers(0, n_days_hist, (self.S, (L + 23) // 24))
                fac = prof[pick].reshape(self.S, -1)[:, :L]
            else:
                fac = 1 + 0.08 * self.rng.standard_normal((self.S, 1))
            fixed_s = fixed[None] * fac
        else:
            fixed_s = fixed[None] * (1 + self.fixed_noise * self.rng.standard_normal((self.S, 1)))
        out = {"fixed": fixed, "pv": Q[:, 1], "carbon": carbon, "price": price,
               "fixed_s": fixed_s, "pv_s": pv_s}
        if self.log_truth:                      # calibration logging only
            for k in ("fixed", "pv", "price", "carbon"):
                out["_true_" + k] = tr[k][t0:t1]
        return out
