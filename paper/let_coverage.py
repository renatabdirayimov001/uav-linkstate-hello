"""Empirical check of the lifetime bound behind Proposition 1 (flat terrain, Python channel).

For opening links (v_r > 0.05 m/s) that are usable (mean SNR >= gamma50), LET_low is computed
from noisy GPS exactly as in the simulator. The realised residual lifetime is the time until
(a) the distance exceeds R_eff (kinematic event) and (b) the mean SNR falls below gamma50 - 3 dB
and stays there for 1 s (channel break, includes shadowing). Coverage = P(realised >= LET_low).
Run from the repository root: python paper/let_coverage.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from sim.mobility import GaussMarkov3D
from sim.channel import Channel
from estimator.link_state import let_lower_bound

rows = []
for v in (10.0, 20.0):
    for seed in range(5):
        rng = np.random.default_rng(seed); mrng = np.random.default_rng(seed + 1)
        n, area, dt, T = 20, 1000 * np.sqrt(2), 0.1, 300.0
        mob = GaussMarkov3D(n, area, v, rng); ch = Channel(n, rng)
        r_eff = 10 ** ((ch.ptx - ch.noise - ch.snr50 - ch.pl0) / (10 * ch.n))
        steps = int(T / dt); P = np.zeros((steps, n, 3)); V = np.zeros((steps, n, 3)); S = np.zeros((steps, n, n))
        pos = np.c_[mob.xy, mob.h]
        for k in range(steps):
            vel = mob.step(dt); prev = pos; pos = np.c_[mob.xy, mob.h]
            ch.update_shadowing(pos, prev); S[k] = ch.mean_snr(pos)[0]; P[k] = pos; V[k] = vel
        for k in range(200, steps - 600, 10):           # one probe per second
            for i in range(n):
                for j in range(i + 1, n):
                    if S[k, i, j] < ch.snr50:
                        continue
                    rel = P[k, i] - P[k, j]; d = np.linalg.norm(rel)
                    dist = d + mrng.normal(0, 3 * np.sqrt(2))
                    vr = rel @ (V[k, i] - V[k, j]) / max(d, 1) + mrng.normal(0, 0.5)
                    if vr <= 0.05:
                        continue
                    _, low = let_lower_bound(dist, vr, r_eff)
                    if not np.isfinite(low) or low > 30:
                        continue
                    dd = np.linalg.norm(P[k:, i] - P[k:, j], axis=1)
                    out = np.where(dd > r_eff)[0]
                    kin = out[0] * dt if len(out) else np.inf
                    bad = S[k:, i, j] < ch.snr50 - 3
                    sus = np.convolve(bad, np.ones(10, int), "valid") == 10
                    ch_t = np.argmax(sus) * dt if sus.any() else np.inf
                    rows.append((v, low, kin, ch_t))
a = np.array(rows)
print(f"probes: {len(a)}  (R_eff = {r_eff:.0f} m)")
for v in (10.0, 20.0):
    b = a[a[:, 0] == v]
    print(f"v = {v:g} m/s: kinematic coverage P(LET_true >= LET_low) = {np.mean(b[:,2] >= b[:,1]):.3f}; "
          f"channel coverage P(break time >= LET_low) = {np.mean(b[:,3] >= b[:,1]):.3f}")
print(f"all: kinematic {np.mean(a[:,2] >= a[:,1]):.3f}, channel {np.mean(a[:,3] >= a[:,1]):.3f}")
# condition of Proposition 1 with the adaptive interval: k_d T* + tau <= realised channel lifetime
kd, tau = 2, 0.3
T = np.clip((a[:, 1] - tau) / kd, 1.0, 3.0)
ok = a[:, 3] >= kd * T + tau
print(f"share of probes where k_d T* + tau_sw <= channel break time: {ok.mean():.3f}")
feas = a[:, 1] >= kd * 1.0 + tau
print(f"probes with LET_low >= k_d T_min + tau ({kd*1.0+tau:.1f} s): {feas.mean():.3f}; "
      f"condition met among them: {ok[feas].mean():.3f}")
nz = a[:, 1] > 0
print(f"non-trivial bounds (LET_low > 0): {nz.mean():.3f}; kinematic coverage {np.mean(a[nz,2] >= a[nz,1]):.3f}, "
      f"channel coverage {np.mean(a[nz,3] >= a[nz,1]):.3f}")
print(f"feasible (LET_low >= 2.3 s): kinematic coverage {np.mean(a[feas,2] >= a[feas,1]):.3f}, "
      f"channel coverage {np.mean(a[feas,3] >= a[feas,1]):.3f}")
