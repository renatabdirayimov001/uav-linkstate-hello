# Link-State-Aware Adaptive HELLO Control for UAV Swarm Networks

Research code for a journal paper and the PhD dissertation of **Renat Abdirayimov**
(specialty 05.04.01, Tashkent University of Information Technologies named after Muhammad al-Khwarizmi).

> **Status:** v2.0.0 — extended experiments (stages 10 and 11). Code, data and all results are public
> (MIT; data CC BY 4.0) and archived on Zenodo: [10.5281/zenodo.24850758](https://doi.org/10.5281/zenodo.24850758) (v2.0.0).

---

## Overview

In flying ad hoc networks (FANETs), HELLO messages are the main way a UAV learns that a
neighbour link is about to fail. A fixed HELLO interval forces a trade-off: short intervals
waste airtime, long intervals detect link breaks too late. Existing adaptive-HELLO schemes
tune the interval from kinematics only (speed, neighbour churn, link-expiration-time
statistics, position-prediction error).

This project studies a different control signal — the **measured state of each link**:

1. **Four-state link estimator** — every neighbour link is classified as
   *Stable*, *Degrading*, *Broken* or *Recovering* from channel observations
   (packet delivery ratio, SNR level and trend, channel busy ratio) combined with a
   kinematic lower bound on the residual link lifetime. Hysteresis separates
   temporary fades (terrain, obstacles) from real link breaks.
2. **Adaptive HELLO interval** — the interval is derived per state from the
   lower confidence bound of the residual lifetime, so that a link break is detected
   before it happens with a target probability, while HELLO overhead stays low on
   stable links.
3. **Proactive relay preparation** — a backup next hop is selected as soon as a
   link enters the *Degrading* state, so traffic can switch without waiting for route
   recomputation.

## Methodology

| Layer | Purpose | Tools |
|---|---|---|
| Real measurements | Calibrate the air-to-air channel; test the estimator on real SNR traces | AERPAW A2A channel-sounding dataset |
| Terrain | Mountain scenario with terrain shadowing | SRTM GL1 30 m DEM, Chimgan–Charvak area (Uzbekistan) |
| Simulation | Main protocol comparison (5–30 UAVs, 5–20 m/s, 20 seeds) | Python discrete-time simulator |
| Validation | Packet-level confirmation of key scenarios | ns-3 (OLSR) |

**Baselines:** fixed HELLO (1 s, 2 s), speed-based adaptive HELLO, minimum-LET HELLO,
LET-distribution HELLO, prediction-error HELLO, fuzzy adaptive beaconing.

**Metrics:** PDR, outage duration, mean and P95 delay, HELLO overhead, PDR per unit
overhead, break-detection delay, unnecessary route switches.

## Repository structure

```
├── config.yaml          # all experiment parameters in one place
├── requirements.txt
├── data/
│   ├── raw/             # downloaded datasets (not tracked)
│   ├── processed/       # cleaned CSV files
│   └── dem/             # terrain rasters (not tracked)
├── scripts/             # data inspection and channel calibration
├── estimator/           # four-state link estimator
├── sim/                 # mobility, channel, MAC, routing, traffic, metrics
├── baselines/           # reference HELLO schemes
├── experiments/         # experiment runners and sweeps
├── results/             # CSV outputs
├── figures/             # plots for the paper
└── docs/                # work plan and notes
```

## Getting started

```bash
python -m venv venv
# Windows: .\venv\Scripts\activate   |   Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Data preparation:

```bash
python scripts/check_dem.py                # verify the terrain raster
python scripts/inspect_aerpaw.py           # list dataset files and preview format
python scripts/prepare_afar.py "data/raw/AFAR  2023_SigMF"   # merge AFAR logs, fit path loss
python scripts/calibrate_channel.py        # A2A small-scale fading (Rician K)
```

See [`data/README.md`](data/README.md) for where to download each dataset and
[`docs/work_plan.md`](docs/work_plan.md) for the full stage-by-stage plan.

## Data sources

- **AERPAW Air-to-Air channel sounding measurement with UAVs** — Dryad,
  doi:[10.5061/dryad.z34tmpgws](https://doi.org/10.5061/dryad.z34tmpgws)
- **AERPAW Find-a-Rover (AFAR) Challenge 2023** — Dryad,
  doi:[10.5061/dryad.18931zd4g](https://doi.org/10.5061/dryad.18931zd4g)
- **NASA SRTM Global 1 arc-second (GL1)**, distributed by OpenTopography,
  doi:[10.5069/G9445JDF](https://doi.org/10.5069/G9445JDF)

BibTeX entries are in [`references/data.bib`](references/data.bib).

## Author

**Renat Abdirayimov** — PhD researcher, Department of Telecommunication Engineering,
Tashkent University of Information Technologies named after Muhammad al-Khwarizmi.

## License

All rights reserved until publication. Please contact the author before reusing any part
of this code or data.

## ns-3 cross-validation (stage 9)

`ns3/uav-hello.cc` re-implements the estimator, the adaptive HELLO interval and the routing
logic on top of the ns-3.49 IEEE 802.11a MAC/PHY (real broadcast HELLOs, timeout-based miss
detection, unicast forwarding with MAC retries), with the same calibrated channel
(n = 2.67, sigma = 6.6 dB, Gudmundson shadowing, Rician K = 10 dB, DEM knife-edge loss).
The 18 Mb/s OFDM mode is used because its 50 % HELLO success point (4.8 dB SNR) matches the
Python PER curve (5 dB).

1. Windows: `.\venv\Scripts\python.exe scripts\export_terrain_grid.py` (terrain grids for ns-3)
2. WSL: `python3 ns3/run_validation.py --ns3 ~/ns-3-dev` (3 scenarios x 7 methods x 20 seeds)
3. `python ns3/analyze_validation.py` (comparison with `results/stage8_runs.csv`)


## Extended experiments (stages 10 and 11, release v2.0.0)

| What | Command | Output |
|---|---|---|
| AFAR re-evaluation (break outcomes, censored delay, RFC 3626, k = 2) | `python experiments/stage10_traces.py 3 6` | `results/stage10_traces*.csv` |
| AFAR leave-one-team-out cross-validation | `python experiments/stage10_loto.py` | `results/stage10_loto.csv` |
| Python simulations (calibration, tuning, main grid, sweep, stress, ablations, air-to-air, group mobility, baseline curves, sensitivity, time step, coverage) | `python experiments/stage10.py` (`--quick` for a smoke test) | `results/stage10_runs.csv`, `stage10_tune_runs.csv`, `stage10_params.json`, `stage10_coverage*.csv` |
| GNSS sensitivity of the lifetime bound | `python experiments/stage10_gnss_sensitivity.py` | `results/stage10_gnss_sensitivity.csv` |
| ns-3 campaign (realistic PHY, RFC 3626, early-degrade curves, oracle misses, group mobility, high speed, load) | `python ns3/run_stage11.py --ns3 ~/ns-3-dev` (inside WSL/Linux) | `results/ns3_stage11_runs.csv` |
| Every number of the paper | `python paper/stats_v2.py` | `results/paper_numbers_v2.txt` |
| Figures of the paper | `python paper/figures/make_figures_v2.py` | `paper/figures/*.pdf` |

The stage 10 runs took 431.7 min and the stage 11 runs 194.5 min on a desktop PC with 7 workers
(Ubuntu 24.04 under WSL2, Python 3.12, ns-3.49). Logs: `results/stage10.log`, `results/stage11.log`.

## Soft-signal comparison (stage 12)

Stage 12 separates the routing signal from the estimator. It adds the miss-count rule of the
four-state model (`Timeout + soft penalties` in the code, **4S-MC** in the paper), a Kalman three-stage
hysteresis (after Zhang et al.), RFC 3626 hysteresis with penalties, the OLSRv2 DAT metric (RFC 7779),
timeouts with k = 3 and 4, a tuned penalty for the cross-layer rule (**4S-XL**) and an ablation of
4S-XL with the calibrated bound.

| What | Command | Output |
|---|---|---|
| Python: tuning, main grid, penalty tuning, ablation | `python experiments/stage12.py` (`--quick` for a smoke test) | `results/stage12_runs.csv`, `stage12_tune_runs.csv`, `stage12_params.json` |
| ns-3: the same baselines in the core scenarios | `python ns3/run_stage11.py --ns3 ~/ns-3-dev --part fair` | `results/ns3_stage11_runs.csv` |
| AFAR cross-validation incl. 4S-MC and the adaptive interval | `python experiments/stage10_loto.py` | `results/stage10_loto.csv` |
| Exploratory non-linearised lifetime bound | `python experiments/stage13_bound_check.py` | `results/stage13_bound_check.csv` |
| Numbers of the stage-12 comparison | `python paper/stats_stage12.py` | `results/paper_numbers_stage12.txt` |
| Check all DOIs of the bibliography against Crossref (needs internet) | `python scripts/check_refs.py` | `results/reference_check.csv` |

The stage 12 Python runs took about 107 min and the ns-3 runs about 23 min with 7 workers.

## Pre-submission checks (stage 14)

`python experiments/stage14.py` re-tunes the soft-signal methods on ten training seeds, ablates 4S-MC,
runs 4S-MC in the stress / air-to-air / group-mobility scenarios, evaluates the non-linearised lifetime
bound on the 120-scenario grid and runs the main grid with the ten-seed selections (`--part final`);
`python ns3/run_stage11.py --ns3 ~/ns-3-dev --part final` does the same in ns-3. Outputs:
`results/stage14_runs.csv`, `stage14_tune_runs.csv`, `stage14_params.json`, `stage14_coverage_flat_nl.csv`.
`python paper/stats_stage12.py` reports the main comparison with the ten-seed selections.
