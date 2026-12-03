"""Stage 4: simulator sanity run.

Usage (from the repository root):
    .\\venv\\Scripts\\python.exe experiments\\stage4_sanity.py

Runs one scenario (10 UAVs in 1 km x 1 km, 10 m/s, Gauss-Markov, flat and mountain terrain, 3 seeds)
with four methods and prints the main metrics. Output: results/stage4_sanity.csv,
figures/stage4_topology.png.
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from estimator.link_state import FourStateEstimator, TimeoutEstimator  # noqa: E402
from sim.network import SimConfig, Simulator  # noqa: E402

DEM = "data/dem/chimyon_srtm30.tif"
PARAMS = "results/stage3_best_params.json"


def methods():
    prm = {}
    if os.path.exists(PARAMS):
        with open(PARAMS) as fh:
            prm = json.load(fh)["proposed"]
    return {
        "OLSR HELLO 2 s (k=3)": dict(factory=lambda th, r: TimeoutEstimator(k=3, t_fixed=2.0)),
        "Fixed HELLO 1 s (k=3)": dict(factory=lambda th, r: TimeoutEstimator(k=3, t_fixed=1.0)),
        "Proposed (fixed T = 1 s)": dict(
            factory=lambda th, r: FourStateEstimator(th, r, t_fixed=1.0, **prm), proactive=True),
        "Proposed (adaptive T)": dict(
            factory=lambda th, r: FourStateEstimator(th, r, adaptive=True, **prm), proactive=True),
    }


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    terrains = {"flat": None}
    if os.path.exists(DEM):
        terrains["mountain"] = DEM
    else:
        print(f"{DEM} not found: running flat terrain only")
    rows = []
    for tname, tpath in terrains.items():
        for seed in range(3):
            for name, meth in methods().items():
                cfg = SimConfig(n_uav=10, speed=10.0, area=1000.0, terrain_path=tpath)
                t0 = time.time()
                r = Simulator(cfg, meth, seed).run()
                r.update(method=name, terrain=tname, seed=seed, runtime_s=time.time() - t0)
                rows.append(r)
                print(f"{tname:8s} seed {seed} {name:26s} PDR {r['pdr']:.3f}  "
                      f"HELLO/s {r['hellos_per_s_per_node']:.2f}  ({r['runtime_s']:.1f} s)")
    df = pd.DataFrame(rows)
    df.to_csv("results/stage4_sanity.csv", index=False)
    cols = ["pdr", "delay_mean_ms", "delay_p95_ms", "outage_%", "hellos_per_s_per_node",
            "hello_Bps_per_node", "false_down_%", "missed_down_%", "detect_delay_s"]
    pd.set_option("display.width", 250)
    print(df.groupby(["terrain", "method"])[cols].mean().round(3).to_string())

    # topology snapshot figure (last mountain or flat run)
    cfg = SimConfig(n_uav=10, speed=10.0, area=1000.0, terrain_path=terrains.get("mountain"))
    sim = Simulator(cfg, methods()["Proposed (fixed T = 1 s)"], 0)
    sim.cfg.duration = 60.0
    sim.run()
    pos = sim.positions()
    plt.figure(figsize=(6, 6))
    if sim.terrain is not None:
        plt.imshow(sim.terrain.z, origin="lower", extent=[0, cfg.area, 0, cfg.area], cmap="terrain")
        plt.colorbar(label="Elevation (m)")
    for (rx, tx), e in sim.est.items():
        if rx < tx and sim.believed_up(rx, tx):
            plt.plot(pos[[rx, tx], 0], pos[[rx, tx], 1],
                     color="tab:orange" if e.state == "Degrading" else "k", lw=0.8)
    plt.scatter(pos[:-1, 0], pos[:-1, 1], c="tab:blue", s=30, label="UAV", zorder=3)
    plt.scatter(*pos[-1, :2], c="tab:red", marker="s", s=60, label="ground station", zorder=3)
    plt.legend(loc="upper right")
    plt.title("Believed links at t = 60 s (black Stable, orange Degrading)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.tight_layout()
    plt.savefig("figures/stage4_topology.png", dpi=200)
    print("Saved results/stage4_sanity.csv and figures/stage4_topology.png")


if __name__ == "__main__":
    main()
