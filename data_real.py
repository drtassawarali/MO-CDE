"""Real 2024 inputs for the California (CAISO) case study.

All series are hourly in local standard time (UTC-8, no DST shift).
  pv_truth      : on-site PV AC output (kW) from NSRDB 2024 irradiance (Sacramento)
  carbon        : CAISO production-based carbon intensity (gCO2/kWh), EIA-930
  price         : CAISO day-ahead LMP at TH_NP15_GEN-APND ($/MWh), OASIS
  fixed         : inflexible load (busy servers) shaped by the Alibaba 2018
                  machine_usage CPU profile (8 days, tiled)
  jobs          : flexible work from Alibaba 2018 batch_task arrivals
"""
import os

import numpy as np
import pandas as pd
import pvlib

from config import DCConfig, SimConfig, WorkloadConfig

P = os.path.join(os.path.dirname(__file__), "data_processed")
# Region is chosen by the REGION environment variable (inherited by workers).
REGIONS = {
    "caiso": dict(lat=38.57, lon=-121.50, alt=10, tz="Etc/GMT+8",      # Sacramento, UTC-8
                  nsrdb="nsrdb_sacramento_2021_2024.csv"),
    "ercot": dict(lat=30.27, lon=-97.74, alt=150, tz="Etc/GMT+6",      # Austin, UTC-6
                  nsrdb="nsrdb_austin_2021_2024.csv"),
    "pjm": dict(lat=39.04, lon=-77.49, alt=90, tz="Etc/GMT+5",         # Ashburn, VA, UTC-5
                nsrdb="nsrdb_ashburn_2021_2024.csv"),
    "de": dict(lat=50.11, lon=8.68, alt=105, tz="Etc/GMT-1",           # Frankfurt, UTC+1
               nsrdb="openmeteo_frankfurt_2021_2024.csv"),             # Open-Meteo (ERA5-based)
}
REGION = os.environ.get("REGION", "caiso").lower()
_R = REGIONS[REGION]
LAT, LON, ALT, TZ = _R["lat"], _R["lon"], _R["alt"], _R["tz"]


def nsrdb(years=(2021, 2022, 2023, 2024)):
    s = pd.read_csv(os.path.join(P, _R["nsrdb"]), parse_dates=["time_local"])
    s = s[s.time_local.dt.year.isin(years)].copy()
    # NSRDB stamps are mid-hour (:30); index each row by the hour it covers
    s.index = (s.time_local - pd.Timedelta(minutes=30)).dt.tz_localize(TZ)
    return s


def clearsky(index):
    loc = pvlib.location.Location(LAT, LON, tz=TZ, altitude=ALT)
    return loc.get_clearsky(index + pd.Timedelta(minutes=30), model="ineichen").set_index(index)


def pv_power(df, dc: DCConfig):
    """PV AC power (kW) from ghi/dni/dhi/temp/wind (PVWatts, fixed tilt)."""
    mid = df.index + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(mid, LAT, LON, altitude=ALT)
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=LAT, surface_azimuth=180, solar_zenith=sp["apparent_zenith"].to_numpy(),
        solar_azimuth=sp["azimuth"].to_numpy(), dni=df["dni"].to_numpy(),
        ghi=df["ghi"].to_numpy(), dhi=df["dhi"].to_numpy())
    poa_g = np.nan_to_num(np.asarray(poa["poa_global"], float))
    tc = pvlib.temperature.sapm_cell(poa_g, df["temp_air"].to_numpy(), df["wind_speed"].to_numpy(),
                                     **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"])
    pdc = pvlib.pvsystem.pvwatts_dc(poa_g, tc, pdc0=dc.pv_kwp * 1000, gamma_pdc=-0.004)
    return np.clip(np.asarray(pdc), 0, None) * 0.96 / 1000


def carbon_2024():
    if REGION != "caiso":
        c = pd.read_csv(os.path.join(P, f"{REGION}_carbon_2024.csv"), parse_dates=["t_local_std"])
        return pd.Series(c.carbon_g_per_kwh.to_numpy(), index=c.t_local_std)
    c = pd.read_csv(os.path.join(P, "caiso_carbon_2024.csv"))
    t = pd.to_datetime(c.local_time_end, format="%m/%d/%Y %I:%M:%S %p") - pd.Timedelta(hours=1)
    s = pd.Series(c.carbon_g_per_kwh.to_numpy(), index=t)
    s = s[~s.index.duplicated()].sort_index()
    idx = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h")
    return s.reindex(idx).interpolate().bfill().ffill()


def price_2024():
    if REGION != "caiso":
        p = pd.read_csv(os.path.join(P, f"{REGION}_dam_2024.csv"), parse_dates=["t_local_std"])
        return pd.Series(p.price_usd_mwh.to_numpy(), index=p.t_local_std)
    files = sorted(f for f in os.listdir(P) if f.startswith("caiso_np15_dam_2024"))
    p = pd.concat([pd.read_csv(os.path.join(P, f), parse_dates=["t"]) for f in files])
    t = p.t.dt.tz_convert(TZ).dt.tz_localize(None)
    s = pd.Series(p.lmp_usd_mwh.to_numpy(), index=t).groupby(level=0).mean().sort_index()
    return s


def machine_profile():
    m = pd.read_csv(os.path.join(P, "alibaba_machine_usage_300s.csv"))
    cpu = m.cpu_util_percent.to_numpy() / 100
    n = len(cpu) // 12 * 12
    return cpu[:n].reshape(-1, 12).mean(1)          # hourly cluster CPU utilisation


def build_real(start="2024-01-01", dc=None, wl=None, sim=None, slack_classes=None):
    """Truth series over [start, start + n_days*24 + horizon)."""
    from data import alibaba_flexible_jobs
    dc, wl, sim = dc or DCConfig(), wl or WorkloadConfig(), sim or SimConfig()
    rng = np.random.default_rng(sim.seed)
    T = sim.n_days * 24 + sim.horizon_h
    idx = pd.date_range(start, periods=T, freq="h")

    irr = nsrdb((2024,))
    irr = irr.reindex(idx.tz_localize(TZ))
    pv = pv_power(irr, dc)
    carbon = carbon_2024().reindex(idx).to_numpy()
    price_s = price_2024()
    price = price_s.reindex(idx).to_numpy()
    if np.isnan(price).any():
        raise ValueError(f"price data missing for {np.isnan(price).sum()} of {T} hours "
                         f"(have {price_s.index.min()} .. {price_s.index.max()})")
    # inflexible load: Alibaba hourly CPU profile, rescaled to the configured mean
    prof = np.resize(machine_profile(), T)
    fixed = np.clip(prof / prof.mean() * wl.fixed_mean_util, 0.05, 0.95) * dc.n_servers
    jobs = (alibaba_flexible_jobs(fixed, wl, sim, rng) if slack_classes is None
            else alibaba_flexible_jobs(fixed, wl, sim, rng, slack_classes=slack_classes))
    truth = {"fixed": fixed, "pv": pv, "carbon": carbon, "price": price}
    return dc, wl, sim, truth, jobs, idx
