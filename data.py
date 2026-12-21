"""Input data for the simulator.

Two kinds of loader live here:
  * real loaders (to be added once the datasets are available), and
  * Synthetic generators, used only to build and test the pipeline.

Every placeholder series is flagged in its docstring. No placeholder output
may appear in the manuscript.
"""
import os

import numpy as np
import pandas as pd
import pvlib

from config import DCConfig, SimConfig, WorkloadConfig


# ----------------------------------------------------------------- solar ----
def pv_from_pvlib_tmy(dc: DCConfig, sim: SimConfig) -> np.ndarray:
    """Hourly PV AC-side output (kW) for the simulated window.

    Synthetic: uses the typical-meteorological-year file bundled with pvlib
    (Greensboro, NC). Real irradiance is used, but for the wrong site and a
    synthetic 'typical' year. Replace with NREL NSRDB for the study region.
    """
    path = os.path.join(os.path.dirname(pvlib.__file__), "data", "723170TYA.CSV")
    tmy, meta = pvlib.iotools.read_tmy3(path, map_variables=True)
    solpos = pvlib.solarposition.get_solarposition(
        tmy.index, meta["latitude"], meta["longitude"], altitude=meta["altitude"])
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=abs(meta["latitude"]), surface_azimuth=180,
        solar_zenith=solpos["apparent_zenith"], solar_azimuth=solpos["azimuth"],
        dni=tmy["dni"], ghi=tmy["ghi"], dhi=tmy["dhi"])
    t_cell = pvlib.temperature.sapm_cell(
        poa["poa_global"], tmy["temp_air"], tmy["wind_speed"],
        **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"])
    pdc = pvlib.pvsystem.pvwatts_dc(poa["poa_global"].fillna(0), t_cell,
                                    pdc0=dc.pv_kwp * 1000, gamma_pdc=-0.004)
    pac_kw = (pdc.clip(lower=0) * 0.96 / 1000).to_numpy()   # 96 % inverter eff.
    start = (sim.start_doy - 1) * 24
    n = (sim.n_days * 24) + sim.horizon_h
    return np.resize(pac_kw[start:], n)                       # wrap if needed


# ------------------------------------------------------- grid signals ----
def synthetic_grid_signals(pv_kw: np.ndarray, sim: SimConfig, rng):
    """Hourly carbon intensity (gCO2/kWh) and price ($/MWh).

    Synthetic: shapes mimic a solar-heavy grid (midday dip, evening peak)
    and are driven by the local PV profile. Replace with Electricity Maps (or
    UK Carbon Intensity) and CAISO OASIS / ENTSO-E data for the study region.
    """
    n = len(pv_kw)
    hour = np.arange(n) % 24
    solar = pv_kw / max(pv_kw.max(), 1e-9)
    evening = np.exp(-0.5 * ((hour - 19) / 2.0) ** 2)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.85 * ar[t - 1] + rng.normal(0, 1)
    carbon = np.clip(260 - 150 * solar + 60 * evening + 8 * ar, 40, None)
    price = np.clip(55 - 35 * solar + 50 * evening + 4 * ar, 5, None)
    return carbon, price


# ------------------------------------------------------------ workload ----
def synthetic_workload(dc: DCConfig, wl: WorkloadConfig, sim: SimConfig, rng):
    """Inflexible load (busy servers per hour) and a table of flexible jobs.

    Synthetic: replace with Google ClusterData 2019 (priority tiers split
    flexible from inflexible work) and Alibaba 2018 (batch vs online).
    Jobs: arrival hour, deadline hour (absolute), work in server-hours.
    """
    n = sim.n_days * 24 + sim.horizon_h
    hour = np.arange(n) % 24
    fixed_util = (wl.fixed_mean_util
                  + wl.fixed_daily_amp * np.sin(2 * np.pi * (hour - 8) / 24)
                  + rng.normal(0, 0.02, n))
    fixed = np.clip(fixed_util, 0.05, 0.9) * dc.n_servers

    daily_fixed_work = fixed[:24].sum()
    daily_flex_work = wl.flex_share / (1 - wl.flex_share) * daily_fixed_work
    arr_w = 0.4 + np.exp(-0.5 * ((np.arange(24) - 13) / 4.0) ** 2)
    arr_w /= arr_w.sum()

    rows = []
    for d in range(sim.n_days):
        hrs = rng.choice(24, size=wl.jobs_per_day, p=arr_w) + 24 * d
        size = rng.lognormal(0, 0.8, wl.jobs_per_day)
        size *= daily_flex_work / size.sum()
        slack = rng.integers(wl.slack_hours[0], wl.slack_hours[1] + 1, wl.jobs_per_day)
        for a, s, w in zip(hrs, slack, size):
            rows.append((int(a), int(min(a + s, n - 1)), float(w)))
    jobs = pd.DataFrame(rows, columns=["arrival", "deadline", "work"])
    jobs["day"] = jobs["arrival"] // 24
    return fixed, jobs


# ----------------------------------------------------------- forecasts ----
def noisy_point_forecasts(truth: dict, rng, err=None):
    """Point forecasts = truth with multiplicative noise.

    Synthetic noisy forecasts for pipeline tests only. `err`
    sets the relative error per series.
    """
    err = err or {"fixed": 0.05, "pv": 0.25, "carbon": 0.08, "price": 0.10}
    fc = {}
    for k, v in truth.items():
        noise = rng.normal(0, err.get(k, 0.0), len(v))
        fc[k] = np.clip(v * (1 + noise), 0, None)
    return fc


# ------------------------------------------------------------ real data ----
PROCESSED = os.path.join(os.path.dirname(__file__), "data_processed")


def caiso_carbon(sim: SimConfig, year=2022) -> np.ndarray:
    """REAL: hourly CAISO carbon intensity (gCO2/kWh), 2022.

    Built from EIA-930 hourly net generation by fuel for balancing authority
    CISO, times EIA direct emission rates (coal 2.31, gas 0.96, petroleum
    2.46 lb CO2/kWh; other fuels zero). Production-based: imports excluded.
    """
    c = pd.read_csv(os.path.join(PROCESSED, "caiso_carbon_2022H1.csv"))
    t = pd.to_datetime(c["local_time_end"], format="%m/%d/%Y %I:%M:%S %p") - pd.Timedelta(hours=1)
    s = pd.Series(c["carbon_g_per_kwh"].to_numpy(), index=t)
    s = s[~s.index.duplicated()].sort_index()
    s = s.reindex(pd.date_range(f"{year}-01-01", s.index.max(), freq="h")).interpolate().bfill()
    start = (sim.start_doy - 1) * 24
    n = sim.n_days * 24 + sim.horizon_h
    if start + n > len(s):
        raise ValueError("carbon data does not cover the simulated window")
    return s.to_numpy()[start:start + n]


def alibaba_flexible_jobs(fixed, wl: WorkloadConfig, sim: SimConfig, rng,
                          slack_classes=((4, 0.4), (12, 0.3), (24, 0.2), (36, 0.1))):
    """REAL arrival pattern: hourly batch work submitted in the Alibaba 2018
    trace (8 days, tiled to the simulated window), rescaled so flexible work
    is `flex_share` of all work.

    ASSUMPTIONS (state in the paper): trace hour 0 is local midnight; the trace
    has no deadlines, so each hour's work is split into slack classes with
    the shares in `slack_classes` (assumed shares; see Section 3.2 of the paper).
    Each (hour, slack class) pair becomes one job group.
    """
    a = pd.read_csv(os.path.join(PROCESSED, "alibaba_hourly_arrivals.csv"))
    prof = (a.set_index("hour")["core_hours"].reindex(range(192), fill_value=0.0)).to_numpy()
    n = sim.n_days * 24
    prof = np.resize(prof, n)
    daily_fixed_work = fixed[:24 * sim.n_days].sum() / sim.n_days
    target = wl.flex_share / (1 - wl.flex_share) * daily_fixed_work * sim.n_days
    work = prof * target / prof.sum()
    T = n + sim.horizon_h
    rows = []
    for h in range(n):
        for slack, share in slack_classes:
            if work[h] > 0:
                rows.append((h, min(h + slack, T - 1), work[h] * share))
    jobs = pd.DataFrame(rows, columns=["arrival", "deadline", "work"])
    jobs["day"] = jobs["arrival"] // 24
    return jobs


def build_inputs(dc=None, wl=None, sim=None, real=False):
    """real=False: all placeholder. real=True: real carbon (CAISO 2022) and
    real Alibaba arrival pattern; PV, prices and inflexible load are still
    placeholders until NSRDB, CAISO OASIS and machine_usage are available."""
    dc, wl, sim = dc or DCConfig(), wl or WorkloadConfig(), sim or SimConfig()
    rng = np.random.default_rng(sim.seed)
    pv = pv_from_pvlib_tmy(dc, sim)
    carbon, price = synthetic_grid_signals(pv, sim, rng)
    fixed, jobs = synthetic_workload(dc, wl, sim, rng)
    if real:
        carbon = caiso_carbon(sim)
        jobs = alibaba_flexible_jobs(fixed, wl, sim, rng)
    truth = {"fixed": fixed, "pv": pv, "carbon": carbon, "price": price}
    fc = noisy_point_forecasts(truth, rng)
    return dc, wl, sim, truth, fc, jobs
