"""Experiment configuration for Paper A (renewable-aware datacenter scheduling).

Values are the nominal settings of the paper (Table 3); experiment scripts
override fixed_mean_util=0.60 and flex_share=0.35.
"""
from dataclasses import dataclass


@dataclass
class DCConfig:
    n_servers: int = 1000          # datacenter size (servers)
    p_idle_kw: float = 0.10        # idle power per server (kW)
    p_peak_kw: float = 0.25        # peak power per server (kW)
    pue: float = 1.30              # power usage effectiveness
    pv_kwp: float = 250.0          # on-site PV array size (kWp)
    # Server power-down: only enough servers stay on to carry the busy load
    # at utilisation u_max; idle servers are switched off.
    power_down: bool = True
    u_max: float = 0.85            # target utilisation of active servers
    e_wake_kwh: float = 0.01       # energy to boot one server


@dataclass
class WorkloadConfig:
    fixed_mean_util: float = 0.45  # mean utilisation of inflexible load
    fixed_daily_amp: float = 0.12  # diurnal swing of inflexible load
    flex_share: float = 0.30       # share of total work that is deferrable
    jobs_per_day: int = 400        # flexible job submissions per day
    slack_hours: tuple = (4, 36)   # min/max deadline slack (hours)


@dataclass
class SimConfig:
    start_doy: int = 152           # simulation start (day of year; 152 = 1 June)
    n_days: int = 28               # simulated days per run
    horizon_h: int = 72            # planning horizon so late deadlines fit
    seed: int = 0
    # Single-objective baselines minimise  cost($) + carbon_price * CO2(kg).
    carbon_price_usd_per_kg: float = 0.10   # $100 per tonne CO2
