"""Train the evolutionary deep quantile PV forecaster for the current REGION.
Train 2021-2023, test 2024. Saves pv_qnn.pkl (caiso) or pv_qnn_<region>.pkl.
Usage: REGION=ercot python train_forecaster.py"""
import pickle

import numpy as np

from data_real import REGION, clearsky, nsrdb
from forecast import coverage_report, pv_dataset, train_hybrid

OUT = "pv_qnn.pkl" if REGION == "caiso" else f"pv_qnn_{REGION}.pkl"


def data(years):
    irr = nsrdb(years)
    return pv_dataset(irr, clearsky(irr.index))


if __name__ == "__main__":
    X, y, _ = data((2021, 2022, 2023))
    Xt, yt, _ = data((2024,))
    net, theta, theta_de = train_hybrid(X, y, seed=0)
    q = net.forward(theta, Xt)[0]
    print(REGION, "test 2024:", coverage_report(yt, q))
    # persistence reference: yesterday's GHI at the same hour (feature 5)
    print("persistence MAE:", float(np.abs(yt - Xt[:, 5]).mean()))
    pickle.dump({"net": net, "theta": theta, "theta_de": theta_de}, open(OUT, "wb"))
    print("saved", OUT)
