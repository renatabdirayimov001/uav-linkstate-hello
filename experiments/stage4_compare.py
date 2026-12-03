"""Compare all methods on TEST seeds (0-9) in one scenario, flat and mountain terrain.

Usage: .\\venv\\Scripts\\python.exe experiments\\stage4_compare.py
Run experiments\\stage4_tune.py first (otherwise default parameters are used).
Output: results/stage4_compare.csv, results/stage4_compare_summary.csv,
        figures/stage4_pdr_overhead.png   (takes about 10-15 minutes)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.network import SimConfig, Simulator  # noqa: E402
from sim_methods import all_methods, proposed_params  # noqa: E402

DEM = "data/dem/chimyon_srtm30.tif"
SEEDS = range(10)
COLS = ["pdr", "outage_%", "delay_p95_ms", "hellos_per_s_per_node", "hello_Bps_per_node",
        "detect_delay_s", "missed_down_%", "false_down_%"]


def main():
    print("Proposed parameters:", proposed_params())
    rows = []
    terrains = {"flat": None, "mountain": DEM if os.path.exists(DEM) else None}
    for tname, tpath in terrains.items():
        for seed in SEEDS:
            for name, meth in all_methods().items():
                cfg = SimConfig(n_uav=10, speed=10.0, area=1000.0, terrain_path=tpath)
                r = Simulator(cfg, meth, seed).run()
                r.update(method=name, terrain=tname, seed=seed)
                rows.append(r)
            print(f"{tname} seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv("results/stage4_compare.csv", index=False)
    g = df.groupby(["terrain", "method"])[COLS]
    summ = g.mean().round(3)
    ci = (1.96 * g.std() / np.sqrt(len(SEEDS))).round(3).add_suffix("_ci95")
    out = pd.concat([summ, ci[["pdr_ci95", "outage_%_ci95"]]], axis=1)
    out.to_csv("results/stage4_compare_summary.csv")
    pd.set_option("display.width", 250)
    print(out.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for a, (tname, sub) in zip(ax, summ.groupby(level=0)):
        for (_, m), r in sub.iterrows():
            mk = "*" if m.startswith("Proposed") else "o"
            a.scatter(r.hello_Bps_per_node, r.pdr, s=120 if mk == "*" else 50, marker=mk, label=m)
        a.set_title(f"{tname} terrain (upper-left is better)")
        a.set_xlabel("HELLO overhead (bytes/s per node)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Packet delivery ratio")
    ax[1].legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/stage4_pdr_overhead.png", dpi=200)
    print("Saved results/stage4_compare*.csv and figures/stage4_pdr_overhead.png")


if __name__ == "__main__":
    main()
