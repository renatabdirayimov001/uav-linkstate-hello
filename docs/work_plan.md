# Work plan

| Week | Stage | Output |
|---|---|---|
| 1 | 0. Environment, repository | this repo, `requirements.txt` |
| 1 | 1. Data: AERPAW A2A dataset, SRTM DEM | `data/processed/a2a.csv`, `data/dem/chimyon_srtm30.tif` |
| 1 | 2. Channel calibration | `results/channel_params.csv` (n, P0, σ, d_corr, K) |
| 2 | 3. Four-state estimator on real SNR traces | lead time, false-break rate, fade/break F1 vs. 4 references |
| 3–4 | 4. Simulator core (mobility, channel + terrain, MAC, OLSR-like routing, traffic, metrics) | sanity run with fixed HELLO |
| 5 | 5. Proposed scheme: Kalman LET lower bound, state-driven HELLO interval, proactive relay | `estimator/`, `sim/` |
| 5 | 6. Baselines and ablation variants | `baselines/` |
| 6–7 | 7. Experiment grid: N × speed × terrain × 20 seeds; sensitivity | `results/summary.csv` |
| 8–9 | 8. ns-3 validation (3 scenarios); 9. figures and tables | comparison table, `figures/` |
| 10–12 | Paper writing and submission | manuscript |

## Key formulas

Residual-lifetime lower bound:

    LET_low = LET − z·σ_LET            (z = 1.645 for ε = 0.05)
    t_snr   = (SNR_ewma − SNR_th) / (−slope)      (Degrading state only)
    L_low   = min(LET_low, t_snr)

HELLO interval:

    T* = clip((L_low − τ_sw) / k, T_min, T_max)

Stable → T_max · Broken → T_min (probing) · Recovering → T × 1.5 per good HELLO.
A node broadcasts with the minimum T over its neighbours.

## Ground truth for link breaks (stage 3)

A break is SNR below threshold for at least 2 s; shorter drops are temporary fades.
