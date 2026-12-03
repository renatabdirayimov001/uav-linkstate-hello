# Data assessment — AERPAW A2A 3.4 GHz (2026-12-03)

| Item | Value |
|---|---|
| Samples | 1,891 (time 255–786 s, ~9 min) |
| Sampling step | 0.1–0.4 s (median 0.2 s), no gaps > 2 s |
| UAV-to-UAV distance | 18.2–22.1 m (TX hovering, RX orbiting around it) |
| Elevation angle | −86° … +82° |
| Received power | −17.4 … +2.4 dBm, std 1.24 dB |
| Correlation power–distance | 0.01 (distance range too narrow) |
| Fades > 6 dB below median | 6 events, 0.1–0.9 s |
| Rician K (moment method) | ≈ 19 dB (upper bound: wideband averaging smooths fading) |

## Conclusion
- **Not usable** for path-loss exponent fitting (distance spans < 0.1 decade).
- **Not usable** as ground truth for link breaks (no break occurs).
- **Usable** for: small-scale fading bound, short-fade statistics, and a false-break
  test (a correct estimator must not declare a break during these fades).
- Path loss for simulation: free-space / 3GPP A2A LoS (n ≈ 2) plus terrain diffraction;
  K = 10 dB as nominal (literature), 19 dB as sensitivity case.

## Next dataset
AERPAW AFAR 2023 (Dryad doi:10.5061/dryad.18931zd4g, 68.7 MB): air-to-ground RSS and
RSQ with GPS, velocity and attitude over hundreds of metres, real blockage by tree lines.
Use for path-loss fitting and for the four-state estimator on real degrading/fading traces.
