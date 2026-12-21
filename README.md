# MO-CDE: deadline risk, capacity reserves and arrival-aware planning in carbon-aware data-centre scheduling

Code, processed data and raw results for the paper *Calibrated capacity reserves and clustered
differential evolution for carbon- and cost-aware scheduling in solar-powered data centres*
(Ali et al., submitted to *Sustainable Computing: Informatics and Systems*).

## Contents

| File | Purpose |
| --- | --- |
| `cde.py` | DE/clustered-sorted-best/1 (`ClusteredDE`, single- and multi-objective; `clustered=False` is the ablation) and the three-cluster-best form (`DennDE`) |
| `forecast.py`, `train_forecaster.py` | Quantile neural network for GHI (DE weight search + Adam fine-tuning) |
| `forecast_provider.py` | Day-ahead forecasts and scenarios (PV, inflexible load; price known for the current day, then persistence; carbon persistence) |
| `sched_cde.py` | MO-CDE scheduler: plan encoding, decoder, scenario objectives, plan selection, capacity reserve; NSGA-II comparison |
| `schedulers.py` | Baselines: FIFO, greedy carbon, LP and chance-constrained LP (HiGHS) |
| `milp_baselines.py` | Exact MILP baselines (point forecasts; with the 50% reserve; arrival-aware) and MO-CDE with the linear power model |
| `sched_cde_aa.py` | Arrival-aware MO-CDE: forecast arrivals (persistence, lognormal spread per scenario) in the scenario objectives |
| `run_milp.py`, `run_perturb.py`, `run_revision.py`, `analysis_revision.py` | Revision experiments: MILP baselines, perturbed arrivals, recalibrated reserves, carbon-price sweep, and their tables and figure |
| `simulator.py` | Receding-horizon simulator with EDF execution and server power-down |
| `data_real.py`, `data.py`, `prepare_data.py` | Case-study loaders and the script that rebuilds `data_processed/` from the raw downloads |
| `config.py` | Data-centre, workload and simulation parameters |
| `run_*.py`, `calibrate.py`, `rolling_calibration.py` | Experiments (see below) |
| `make_figures.py`, `make_fig_overview.py` | Figures 2–7 and Figure 1 of the paper |
| `results_*.csv`, `calib_log.pkl`, `calib_de.txt` | Raw results behind every table and figure |
| `pv_qnn.pkl`, `pv_qnn_de.pkl` | Trained forecasters (Sacramento, Frankfurt) |

## Reproduce

Python 3.11+. `pip install -r requirements.txt` (`torch` is needed only to retrain the forecaster).
Set `REGION=caiso` (default, Sacramento) or `REGION=de` (Frankfurt).

| Paper item | Command | Output |
| --- | --- | --- |
| Reserve calibration (Fig. 4) | `python run_reserve_grid.py 1 6 3 0.0 0.1 0.2 0.3 0.4 0.5 0.6`; `python calibrate.py results_reserve_m01-06.csv` | `results_reserve_m01-06.csv` |
| Held-out test (Tables 5–6, Figs. 2–3) | `python run_test.py 7 12 5` | `results_test_m07-12.csv` |
| Rolling calibration | `RISK_TOL=0.01 python run_reserve_grid.py 1 12 3 0.3 0.4 0.5 0.6`; `python rolling_calibration.py` | `results_rolling_tol.csv` |
| Ablations (Fig. 5) | `python run_ablation.py`; `python run_cluster_ablation.py`; `python run_denn.py` | `results_ablation.csv` etc. |
| Pareto front (Fig. 6) | `python run_calibration.py` | `calib_log.pkl` |
| Sensitivity (Table 7) | `python run_sensitivity.py`; `python run_sensitivity.py idle` | `results_sensitivity*.csv` |
| Deadline mix (Table 8, Fig. 8b) | `python run_slack.py && python run_slack_recal.py` | `results_slack*.csv` |
| Exact and arrival-aware baselines (Tables 9–10) | `python -c "import run_milp; run_milp.run_all(processes=8)"`; then the held-out batch below | `results_milp_m07-12.csv`, `milp_solver_log_milp_m07-12.csv` |
| Reserve calibration under perturbed arrivals | `python -c "import run_revision as rr; rr.calibrate(processes=16); rr.pick_reserves()"` | `results_rev_calib.csv`, `reserves_rev.json` |
| Held-out months, perturbed arrivals (Tables 9–11, Fig. 7a) | `python -c "import run_revision as rr; rr.heldout(processes=8)"` | `results_rev_heldout.csv` |
| Carbon-price sweep (Fig. 7b) | `python -c "import run_revision as rr; rr.sweep(processes=16)"` | `results_rev_sweep.csv` |
| Tables 9–11 and Fig. 7 | `python analysis_revision.py` | `revision_outputs/` |
| Frankfurt (Table 12, Fig. 8a) | `REGION=de python train_forecaster.py`; `REGION=de python run_reserve_grid.py 1 6 3 0.3 0.4 0.5 0.6 0.7`; `REGION=de R1=0.7 R3=0.6 python run_test.py 7 12 3` | `results_*_de.csv` |
| Figures 1–6 and 8 | `python make_fig_overview.py`; `python make_figures.py` | `figures/` (`fig6_robustness` is the paper's Fig. 8; `fig7_arrivals_robustness` its Fig. 7) |

Scripts append to their CSV and skip finished runs, so they can be stopped and resumed.
`results_perturb_m07-12.csv` is the first perturbation run (reserves not recalibrated); `results_rev_heldout.csv` repeats it with recalibrated reserves and reproduces those runs.
The MILP runs use a 60 s solver limit per daily plan; run them with 8 processes on a comparable CPU, since a slower machine reaches the limit more often.
`run_revision.py` sets one math thread per worker process; without it, runs on Windows can be many times slower.
Month-level statistics in Tables 6 and 10 average seeds within each month and use paired t-tests with Holm correction.

## Data sources

| Input | Source | Licence / terms |
| --- | --- | --- |
| Irradiance, Sacramento 2021–2024 | NREL NSRDB GOES aggregated v4 | Public |
| Carbon intensity, CAISO 2024 | EIA-930 hourly generation by fuel; EIA emission rates | Public domain |
| Day-ahead prices, TH_NP15_GEN-APND 2024 | CAISO OASIS, PRC_LMP DAM | Public |
| Flexible workload | Alibaba cluster-trace-v2018, batch_task (hourly submitted work) | Alibaba Open Cluster Trace Program terms |
| Inflexible load | Fernández-Montes & Fernández-Cerero, DataCenter-Traces-Datasets v2, doi:10.5281/zenodo.14564935 | CC BY 4.0 |
| Irradiance, Frankfurt 2021–2024 | Open-Meteo historical API (ERA5-based) | CC BY 4.0 |
| Prices and generation, Germany 2024 | Energy-Charts (Fraunhofer ISE); data Bundesnetzagentur / SMARD.de | CC BY 4.0 |

Notes: CAISO prices for February–November were transcribed from the OASIS web display (two decimals,
checked with count and sum checksums). The workload traces cover eight days and are tiled over each month.
`ercot_carbon_2024.csv` and `pjm_carbon_2024.csv` are not used in the paper.

## Licence

Code: MIT (see `LICENSE`). Processed data keep the terms of their sources.
