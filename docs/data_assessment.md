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

---

# Data assessment — AERPAW AFAR 2023 testbed (2026-12-03)

| Item | Value |
|---|---|
| Flights | 14 (teams 288, 300, 301, 309, 328 × rover locations 1–3; 309/loc1 has no power log) |
| Samples | 292,455 power + quality samples at ~27–30 Hz, 10–16 min per flight |
| Link | UAV (receiver, 20–48 m height) ↔ ground rover (transmitter, true position known) |
| Distance | 17–397 m |
| Valid samples (quality ≥ 70) | 52.5 % |
| Path loss, all flights | n = 2.67, σ = 6.6 dB, R² = 0.51 |
| Per rover location | n = 2.16 / 2.56 / 3.32, σ = 6.5 / 6.0 / 7.0 dB |
| Low-quality episodes > 2 s | 5–38 per flight, up to ~116 s (real outages) |

Absolute power is receiver-relative (values above 0 dBm occur); exponents and σ are unaffected.

## Use in the paper
- Channel calibration: n ≈ 2.7 (range 2.2–3.3), σ ≈ 6.6 dB for the simulator.
- Ground truth for stage 3: quality < 70 for ≥ 2 s = link break; shorter = temporary fade.
- Limitation to state: air-to-ground, rural site with tree lines; no public long-range A2A
  trace with outages exists.
