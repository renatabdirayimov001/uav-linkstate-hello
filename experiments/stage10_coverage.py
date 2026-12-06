"""Stage 10: calibration and empirical coverage of the lifetime bound used by
the adaptive interval, L_low = min(LET_low, t_snr) (t_snr only outside Stable).

The bound is LET_low = LET - z sigma_LET with
    sigma_LET^2 = (sigma_d^2 + LET^2 sigma_v^2) / v_r^2,
    sigma_d = sqrt(2) sigma_GPS               (independent GNSS errors at the two UAVs)
    sigma_v^2 = sigma_vr^2 + sigma_man^2      (Doppler radial-speed error + manoeuvres)
sigma_man accounts for the change of the relative velocity over the remaining lifetime
(the constant-velocity LET ignores it). It is calibrated on the training seeds (100-102)
as the smallest value with kinematic coverage >= 1 - eps for the decision-relevant probes
(L_low <= k_d T_max + tau_sw), and the coverage is then reported on test seeds 0-4.

Probes: every HELLO update of an opening (v_r > 0.05), usable (mean SNR >= gamma50) link.
Realised lifetimes from the probe time:
  kinematic : distance exceeds R_eff
  channel   : mean SNR below gamma50 - 3 dB for at least 1 s (shadowing, terrain)
CIs: bootstrap over seeds (clusters).

Usage: python experiments/stage10_coverage.py --part calib|test [--workers 7]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
DEM = "data/dem/chimyon_srtm30.tif"
REV = "results/stage10_params.json"
GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
TAU, TMIN, TMAX, Z = 0.3, 1.0, 3.0, 1.645


def simulate(job):
    from sim.network import SimConfig, Simulator
    from sim_methods import stage10_methods
    terr, v, seed = job
    cfg = SimConfig(n_uav=20, speed=float(v), area=1000.0 * np.sqrt(2.0),
                    terrain_path=DEM if terr == "mountain" else None)
    sim = Simulator(cfg, stage10_methods()["Proposed (adaptive T)"], seed)
    snr_log, d_log, probes = [], [], []
    mean_snr = sim.ch.mean_snr

    def rec(pos):
        s, d = mean_snr(pos)
        snr_log.append(s.copy())
        d_log.append(d.copy())
        return s, d
    sim.ch.mean_snr = rec
    send = sim.send_hello

    def send_rec(i, t, snr, d, pos, vel):
        send(i, t, snr, d, pos, vel)
        if t < cfg.warmup:
            return
        k = len(snr_log) - 1
        for j in range(sim.N):
            e = sim.est.get((j, i))
            if j == i or e is None or not hasattr(e, "inputs") or snr[j, i] < sim.ch.snr50:
                continue
            dist, vr, tsnr, uses = e.inputs
            if vr is None or vr <= 0.05:
                continue
            probes.append((k, j, i, dist, vr, tsnr, uses, e.t_cur, e.p["k_deg"]))
    sim.send_hello = send_rec
    sim.run()
    S, D, dt = np.array(snr_log), np.array(d_log), cfg.dt
    rows = []
    for k, j, i, dist, vr, tsnr, uses, tcur, kd in probes:
        if k + 600 > len(D):
            continue                                   # last minute: lifetime censored
        out = np.where(D[k:, j, i] > sim.r_eff)[0]
        kin = out[0] * dt if len(out) else np.inf
        bad = S[k:, j, i] < sim.ch.snr50 - 3
        sus = np.convolve(bad, np.ones(10, int), "valid") == 10
        chn = np.argmax(sus) * dt if sus.any() else np.inf
        rows.append(dict(terrain=terr, speed=v, seed=seed, dist=dist, vr=vr, tsnr=tsnr,
                         uses_tsnr=uses, T=tcur, kd=kd, r_eff=sim.r_eff,
                         sig_d=sim.noise[0], sig_vr=sim.sig_vr, kin=kin, chan=chn))
    return rows


def l_low(df, sigma_man, legacy=False, z=Z, nonlinear=False):
    let = np.maximum(df.r_eff - df.dist, 0) / df.vr
    if legacy:
        sd, sv = 3.0, np.sqrt(2) * 3.0
    else:
        sd, sv = df.sig_d, np.hypot(df.sig_vr, sigma_man)
    if nonlinear:   # stage 14: (R - d - z sd) / (v_r + z sv), no linearisation
        low = np.maximum(df.r_eff - df.dist - z * sd, 0) / (df.vr + z * sv)
    else:
        low = np.maximum(let - z * np.sqrt(sd ** 2 + (let * sv) ** 2) / df.vr, 0)
    return np.where(df.uses_tsnr, np.minimum(low, df.tsnr), low)


def stats(df, low):
    kd = df.kd.values
    rel = (low > 0) & (low <= kd * TMAX + TAU)          # decision-relevant range
    feas = rel & (low >= kd * TMIN + TAU)
    tstar = np.clip((low - TAU) / kd, TMIN, TMAX)
    return dict(n_relevant=int(rel.sum()),
                kin_cov=np.mean(df.kin.values[rel] >= low[rel]) if rel.any() else np.nan,
                chan_cov=np.mean(df.chan.values[rel] >= low[rel]) if rel.any() else np.nan,
                clip_active=np.mean(low[rel] < kd[rel] * TMIN + TAU) if rel.any() else np.nan,
                cond_feasible=np.mean(df.chan.values[feas] >= kd[feas] * tstar[feas] + TAU)
                if feas.any() else np.nan)


def boot_ci(df, f, rng, B=1000):
    seeds = df.seed.unique()
    vals = []
    for _ in range(B):
        b = pd.concat([df[df.seed == s] for s in rng.choice(seeds, len(seeds))])
        vals.append(f(b))
    return np.nanpercentile(vals, [2.5, 97.5])


def run(seeds, workers):
    jobs = [(t, v, s) for t in ("flat", "mountain") for v in (10, 20) for s in seeds]
    if not os.path.exists(DEM):
        jobs = [j for j in jobs if j[0] == "flat"]
        print("DEM not found: flat terrain only")
    with Pool(workers) as p:
        return pd.DataFrame(sum(p.map(simulate, jobs), []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["calib", "test"], required=True)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    if args.part == "calib":
        df = run([100, 101, 102], args.workers)
        rows = [dict(sigma_man=s, **stats(df, l_low(df, s))) for s in GRID]
        rows.append(dict(sigma_man="legacy", **stats(df, l_low(df, 0, legacy=True))))
        res = pd.DataFrame(rows)
        print(res.round(3).to_string(index=False))
        ok = [r for r in rows[:-1] if r["kin_cov"] >= 0.95]
        best = ok[0]["sigma_man"] if ok else GRID[-1]
        prm = json.load(open(REV)) if os.path.exists(REV) else {}
        prm["sigma_man"] = best
        json.dump(prm, open(REV, "w"), indent=2)
        res.to_csv("results/stage10_coverage_calib.csv", index=False)
        print(f"sigma_man = {best} m/s -> {REV}")
        return
    from sim_methods import stage10_params
    sm = stage10_params()["sigma_man"]
    df = run(list(range(args.seeds)), args.workers)
    df.to_csv("results/stage10_coverage_probes.csv.gz", index=False)
    rng = np.random.default_rng(3)
    out = []
    groups = list(df.groupby(["terrain", "speed"])) + [(("all", "all"), df)]
    for bound, kw in [(f"calibrated (sigma_man = {sm:g})", dict(sigma_man=sm)),
                      (f"non-linearised (sigma_man = {sm:g})", dict(sigma_man=sm, nonlinear=True)),
                      ("noise only (sigma_man = 0)", dict(sigma_man=0.0)),
                      ("legacy (stages 4-9)", dict(sigma_man=0.0, legacy=True))]:
        for (terr, v), g in groups:
            r = dict(bound=bound, terrain=terr, speed=v, **stats(g, l_low(g, **kw)))
            for key in ("kin_cov", "chan_cov"):
                lo, hi = boot_ci(g, lambda b: stats(b, l_low(b, **kw))[key], rng)
                r[key + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            out.append(r)
    res = pd.DataFrame(out)
    print(res.round(3).to_string(index=False))
    res.to_csv("results/stage10_coverage.csv", index=False)


if __name__ == "__main__":
    main()
