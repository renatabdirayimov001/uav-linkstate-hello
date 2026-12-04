"""Stage 7: full experiment grid (parallel, resumable).

Usage (from the repository root):
    .\\venv\\Scripts\\python.exe experiments\\stage7_grid.py            # full grid
    .\\venv\\Scripts\\python.exe experiments\\stage7_grid.py --quick    # 2 seeds, smoke test

Grid: N = {10, 20, 30} UAVs (area scaled to keep density), speed = {5, 10, 20} m/s,
terrain = {flat, mountain}, mobility = Gauss-Markov, test seeds 0-9, all methods.
Every finished run is appended to results/stage7_runs.csv, so the script can be stopped
and started again; finished runs are skipped. Summary: results/stage7_summary.csv and
figures/stage7_*.png.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEM = "data/dem/chimyon_srtm30.tif"
RUNS = "results/stage7_runs.csv"
N_UAV = [10, 20, 30]
SPEEDS = [5.0, 10.0, 20.0]
TERRAINS = ["flat", "mountain"]


def one_run(job):
    from sim.network import SimConfig, Simulator
    from sim_methods import all_methods
    n, v, terr, seed, name = job
    area = 1000.0 * np.sqrt(n / 10.0)
    cfg = SimConfig(n_uav=n, speed=v, area=area,
                    terrain_path=DEM if terr == "mountain" else None)
    t0 = time.time()
    r = Simulator(cfg, all_methods()[name], seed).run()
    r.update(n_uav=n, speed=v, terrain=terr, seed=seed, method=name, runtime_s=time.time() - t0)
    return r


def summarise(df):
    keys = ["terrain", "n_uav", "speed", "method"]
    cols = ["pdr", "outage_%", "delay_p95_ms", "hello_Bps_per_node", "detect_delay_s",
            "missed_down_%", "false_down_%"]
    grp = df.groupby(keys)
    out = grp[cols].mean().round(4)
    pdr = grp["pdr"]
    out["pdr_ci95"] = (1.96 * pdr.std() / np.sqrt(pdr.count())).round(4)
    out["runs"] = pdr.count()
    out.to_csv("results/stage7_summary.csv")
    return out


def plots(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["Fixed HELLO 1 s", "OLSR-SLD", "LET-CDF", "Prediction-error (SFA-OLSR)",
            "Proposed (fixed T = 1 s)", "Proposed (terrain-aware adaptive T)"]
    for metric, label in [("pdr", "Packet delivery ratio"),
                          ("hello_Bps_per_node", "HELLO overhead (bytes/s per node)"),
                          ("outage_%", "Outage time (%)")]:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for a, terr in zip(ax, TERRAINS):
            sub = df[(df.terrain == terr) & (df.n_uav == 20)]
            for m in show:
                s = sub[sub.method == m].groupby("speed")[metric]
                if s.ngroups == 0:
                    continue
                mean, ci = s.mean(), 1.96 * s.std() / np.sqrt(s.count())
                a.errorbar(mean.index, mean.values, yerr=ci.values, capsize=3,
                           marker="*" if m.startswith("Proposed") else "o", label=m)
            a.set_title(f"{terr} terrain, 20 UAVs")
            a.set_xlabel("UAV speed (m/s)")
            a.grid(alpha=0.3)
        ax[0].set_ylabel(label)
        ax[1].legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(f"figures/stage7_{metric.replace('%', 'pct')}_vs_speed.png", dpi=200)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    args = ap.parse_args()
    from sim_methods import all_methods
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    seeds = range(2) if args.quick else range(10)
    jobs = [(n, v, t, s, m) for t in TERRAINS for n in N_UAV for v in SPEEDS
            for s in seeds for m in all_methods()]
    done = set()
    if os.path.exists(RUNS):
        prev = pd.read_csv(RUNS)
        done = set(zip(prev.n_uav, prev.speed, prev.terrain, prev.seed, prev.method))
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs in grid, {len(done)} already done, {len(todo)} to go, "
          f"{args.workers} parallel workers")
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(one_run, todo), 1):
            pd.DataFrame([r]).to_csv(RUNS, mode="a", header=not os.path.exists(RUNS), index=False)
            if k % 20 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)} done, {el / 60:.1f} min elapsed, "
                      f"~{el / k * (len(todo) - k) / 60:.0f} min left")
    df = pd.read_csv(RUNS)
    out = summarise(df)
    plots(df)
    pd.set_option("display.width", 250)
    print(out[["pdr", "pdr_ci95", "hello_Bps_per_node", "outage_%"]].to_string())
    print("Saved results/stage7_summary.csv and figures/stage7_*.png")


if __name__ == "__main__":
    main()
