"""Rebuild data_processed/ from the raw downloads in ../03_raw_data.

The experiments read data_processed/ (shipped with the code), so this script is only
needed to audit or regenerate the inputs. Run from the paperA folder:

    python prepare_data.py                 # writes data_rebuilt/
    python prepare_data.py --check         # writes data_rebuilt/ and compares with data_processed/

Status of each series (see the handover guide for details):
  exact       nsrdb_sacramento, de_dam_2024, de_carbon_2024, openmeteo_frankfurt,
              alibaba_machine_usage, ercot/pjm carbon, caiso_np15_dam Jan and Dec
  partial     caiso_np15_dam_2024: only Jan and Dec raw OASIS files were kept. Feb-Nov were
              transcribed from the OASIS web display (two decimals, checksum-verified) and
              exist only in data_processed/. Re-download them from OASIS to rebuild.
  approximate caiso_carbon_2024: the original column set was not saved. This method
              (fossil generation x EIA rates / total net generation) gives a 2024 mean of
              199.9 g/kWh against 192.9 in data_processed/ (median hourly difference 1.3 g/kWh).
  approximate alibaba_hourly_arrivals: the original aggregation was run interactively and
              not saved. This reconstruction reproduces the total job count to 0.01% but
              not the exact hour-by-hour split. data_processed/ is authoritative.
"""
import glob
import json
import os
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "..", "03_raw_data")
OUT = os.path.join(HERE, "data_rebuilt")
REF = os.path.join(HERE, "data_processed")
YEAR_INDEX = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h")
EUR_USD_2024 = 1.082          # ECB 2024 average
LB_TO_G = 453.592
EIA_RATES_LB = {"Coal": 2.31, "Natural Gas": 0.96, "All Petroleum Products": 2.46}   # lb CO2/kWh (EIA FAQ)


def out(name, df):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"  wrote {name} ({len(df)} rows)")


# ---------------------------------------------------------------- California
def nsrdb_sacramento():
    """NSRDB GOES aggregated v4, 38.57N 121.50W, hourly 2021-2024, local standard time (UTC-8).
    Time stamps are mid-hour (hh:30)."""
    frames = []
    for f in sorted(glob.glob(os.path.join(RAW, "nsrdb_sacramento", "*.csv"))):
        d = pd.read_csv(f, skiprows=2)
        t = pd.to_datetime(dict(year=d.Year, month=d.Month, day=d.Day, hour=d.Hour, minute=d.Minute))
        frames.append(pd.DataFrame({"time_local": t, "ghi": d.GHI, "dni": d.DNI, "dhi": d.DHI,
                                    "temp_air": d.Temperature, "wind_speed": d["Wind Speed"]}))
    out("nsrdb_sacramento_2021_2024.csv", pd.concat(frames).sort_values("time_local"))


def _eia():
    fs = sorted(glob.glob(os.path.join(RAW, "eia930", "EIA930_BALANCE_2024_*.csv")))
    return pd.concat([pd.read_csv(f, low_memory=False, thousands=",") for f in fs])


def _carbon(eia, ba):
    """Production-based intensity (g CO2/kWh): fossil generation x EIA rates / total net generation.
    Storage and imports are excluded; other sources count as zero."""
    x = eia[eia["Balancing Authority"] == ba]
    n = lambda c: pd.to_numeric(x[c], errors="coerce")
    e = sum(n(f"Net Generation (MW) from {k}").fillna(0) * r for k, r in EIA_RATES_LB.items()) * LB_TO_G
    return x, e / n("Net Generation (MW)")


def carbon_us():
    eia = _eia()
    x, ci = _carbon(eia, "CISO")                       # CAISO: keyed by EIA local end-of-hour time
    out("caiso_carbon_2024.csv", pd.DataFrame({"local_time_end": x["Local Time at End of Hour"].to_numpy(),
                                               "carbon_g_per_kwh": ci.round(2).to_numpy()}))
    for ba, name, utc_off in (("ERCO", "ercot", -6), ("PJM", "pjm", -5)):   # not used in the paper
        x, ci = _carbon(eia, ba)
        t = pd.to_datetime(x["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p") \
            - pd.Timedelta(hours=1) + pd.Timedelta(hours=utc_off)
        s = pd.Series(ci.to_numpy(), index=t.to_numpy())
        s = s[~s.index.duplicated()].sort_index().reindex(YEAR_INDEX).interpolate().bfill().ffill()
        out(f"{name}_carbon_2024.csv", pd.DataFrame({"t_local_std": YEAR_INDEX, "carbon_g_per_kwh": s.round(2).to_numpy()}))


def caiso_prices():
    """CAISO OASIS PRC_LMP, DAM, node TH_NP15_GEN-APND, LMP component, one file per month."""
    for z in sorted(glob.glob(os.path.join(RAW, "caiso_oasis", "*PRC_LMP_DAM*.zip"))):
        with zipfile.ZipFile(z) as zf:
            d = pd.read_csv(zf.open(zf.namelist()[0]))
        d = d[(d.LMP_TYPE == "LMP") & (d.NODE == "TH_NP15_GEN-APND")]
        t = pd.to_datetime(d.INTERVALSTARTTIME_GMT, utc=True)
        p = pd.DataFrame({"t": t, "lmp_usd_mwh": d.MW}).sort_values("t")
        month = (t.min() - pd.Timedelta(hours=8)).strftime("%Y-%m")
        out(f"caiso_np15_dam_{month}.csv", p)


# ---------------------------------------------------------------- Frankfurt
def frankfurt():
    """Open-Meteo (ERA5-based) hourly radiation; Energy-Charts DE-LU prices and generation.
    Local standard time UTC+1. Radiation values are means of the preceding hour, so the
    end-of-hour UTC stamp is shifted to mid-hour local time."""
    m = pd.read_csv(glob.glob(os.path.join(RAW, "open_meteo", "*.csv"))[0], skiprows=3)
    m.columns = ["time", "temp_air", "wind_speed", "ghi", "dni", "dhi"]
    tl = pd.to_datetime(m.time) + pd.Timedelta(hours=1) - pd.Timedelta(minutes=30)
    out("openmeteo_frankfurt_2021_2024.csv", pd.DataFrame({"time_local": tl, "ghi": m.ghi, "dni": m.dni,
                                                           "dhi": m.dhi, "temp_air": m.temp_air,
                                                           "wind_speed": m.wind_speed}))
    j = json.load(open(os.path.join(RAW, "energy_charts", "de_price_2024.json")))
    p = pd.Series(j["price"], index=pd.to_datetime(j["unix_seconds"], unit="s") + pd.Timedelta(hours=1), dtype=float)
    p = p[~p.index.duplicated()].reindex(YEAR_INDEX).interpolate().bfill().ffill()
    out("de_dam_2024.csv", pd.DataFrame({"t_local_std": YEAR_INDEX, "price_usd_mwh": (p * EUR_USD_2024).round(3)}))

    j = json.load(open(os.path.join(RAW, "energy_charts", "de_public_power_2024.json")))
    t = pd.to_datetime(j["unix_seconds"], unit="s") + pd.Timedelta(hours=1)
    g = pd.DataFrame({q["name"]: q["data"] for q in j["production_types"]}, index=t).astype(float)
    ef = {"Fossil brown coal / lignite": 1.10, "Fossil hard coal": 1.048, "Fossil coal-derived gas": 1.048,
          "Fossil gas": 0.435, "Fossil oil": 1.116}                       # kg CO2/kWh
    gen = ["Hydro Run-of-River", "Biomass", "Fossil brown coal / lignite", "Fossil hard coal", "Fossil oil",
           "Fossil coal-derived gas", "Fossil gas", "Geothermal", "Hydro water reservoir", "Others", "Waste",
           "Wind offshore", "Wind onshore", "Solar"]
    h = g.resample("h").mean()
    ci = sum(h[k].clip(lower=0) * v for k, v in ef.items()) / h[gen].clip(lower=0).sum(axis=1) * 1000
    ci = ci.reindex(YEAR_INDEX).interpolate().bfill().ffill()
    out("de_carbon_2024.csv", pd.DataFrame({"t_local_std": YEAR_INDEX, "carbon_g_per_kwh": ci.round(2).to_numpy()}))


# ---------------------------------------------------------------- workload
def alibaba():
    """Inflexible load: the Zenodo 300-s cluster averages are used as is.
    Flexible work (APPROXIMATE): Alibaba v2018 batch_task, tasks with status Terminated,
    core-hours = instances x plan_cpu/100 x duration, summed per job and placed at the hour
    of the job's first task start."""
    src = glob.glob(os.path.join(RAW, "alibaba", "machine_usage*.csv"))[0]
    out("alibaba_machine_usage_300s.csv", pd.read_csv(src))
    tgz = os.path.join(RAW, "alibaba", "batch_task_tar.gz")
    cols = ["task_name", "instance_num", "job_name", "task_type", "status", "start_time", "end_time",
            "plan_cpu", "plan_mem"]
    parts = []
    with tarfile.open(tgz) as tf:
        f = tf.extractfile("batch_task.csv")
        for ch in pd.read_csv(f, names=cols, chunksize=2_000_000,
                              usecols=["instance_num", "job_name", "status", "start_time", "end_time", "plan_cpu"]):
            ch = ch[(ch.status == "Terminated") & (ch.end_time >= ch.start_time)]
            ch = ch.assign(ch=ch.instance_num * ch.plan_cpu / 100 * (ch.end_time - ch.start_time) / 3600)
            parts.append(ch.groupby("job_name").agg(t0=("start_time", "min"), ch=("ch", "sum")))
    jb = pd.concat(parts).groupby(level=0).agg(t0=("t0", "min"), ch=("ch", "sum"))
    jb["hour"] = (jb.t0 // 3600).astype(int)
    a = jb.groupby("hour").agg(core_hours=("ch", "sum"), jobs=("ch", "size")).reset_index()
    out("alibaba_hourly_arrivals.csv", a)


def check():
    print("\nComparison with data_processed/:")
    for f in sorted(os.listdir(OUT)):
        a, b = pd.read_csv(os.path.join(OUT, f)), pd.read_csv(os.path.join(REF, f))
        num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
        if len(a) != len(b):
            print(f"  {f:38s} rows {len(a)} vs {len(b)}")
            continue
        if "time_local" in a.columns:
            a, b = a.sort_values("time_local").reset_index(drop=True), b.sort_values("time_local").reset_index(drop=True)
        diff = max(float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in num)
        print(f"  {f:38s} rows match; max abs difference {diff:.4g}")


if __name__ == "__main__":
    for step in (nsrdb_sacramento, carbon_us, caiso_prices, frankfurt, alibaba):
        print(step.__name__)
        step()
    if "--check" in sys.argv:
        check()
