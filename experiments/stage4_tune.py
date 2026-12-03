"""Tune the proposed estimator inside the simulator on TRAINING seeds only.

Usage: .\\venv\\Scripts\\python.exe experiments\\stage4_tune.py
Training seeds 100-102, 10 UAVs, 10 m/s, flat + mountain terrain.
Rule: maximise mean PDR of the terrain-aware adaptive variant, subject to its HELLO rate being
below that of fixed 1 s HELLO; ties broken by lower outage.
Output: results/sim_params.json, results/sim_tuning.csv  (takes about 5-10 minutes)
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.network import SimConfig, Simulator  # noqa: E402
from sim_methods import DEFAULT_PRM, SIM_PARAMS, proposed  # noqa: E402

DEM = "data/dem/chimyon_srtm30.tif"
SEEDS = [100, 101, 102]
GRID = {"m_enter": [2.0, 4.0], "k_stable": [4, 5], "k_deg": [2, 3], "m_recover": [1, 2],
        "slope_th": [-1.5, -3.0]}


def evaluate(meth):
    rs = []
    for tpath in (None, DEM if os.path.exists(DEM) else None):
        for s in SEEDS:
            cfg = SimConfig(n_uav=10, speed=10.0, area=1000.0, duration=150.0, terrain_path=tpath)
            rs.append(Simulator(cfg, meth, s).run())
    return {k: float(np.nanmean([r[k] for r in rs])) for k in rs[0]}


def main():
    os.makedirs("results", exist_ok=True)
    rows = []
    for vals in itertools.product(*GRID.values()):
        prm = {**DEFAULT_PRM, **dict(zip(GRID, vals))}
        if prm["k_deg"] >= prm["k_stable"]:
            continue
        prm["k_mid"] = max(prm["k_deg"], prm["k_stable"] - 1)
        prm["m_exit"] = prm["m_enter"] + 2.0
        r = evaluate(proposed(prm, adaptive=True, terrain_aware=True))
        rows.append({**prm, **r})
        print(f"{dict(zip(GRID, vals))} -> PDR {r['pdr']:.4f}  outage {r['outage_%']:.2f}%  "
              f"HELLO/s {r['hellos_per_s_per_node']:.2f}")
    tab = pd.DataFrame(rows)
    tab.to_csv("results/sim_tuning.csv", index=False)
    ok = tab[tab.hellos_per_s_per_node < 0.95]
    best = (ok if len(ok) else tab).sort_values(["pdr", "outage_%"], ascending=[False, True]).iloc[0]
    prm = {k: (int(best[k]) if isinstance(DEFAULT_PRM[k], int) else float(best[k])) for k in DEFAULT_PRM}
    with open(SIM_PARAMS, "w") as fh:
        json.dump({"train_seeds": SEEDS, "proposed": prm}, fh, indent=2)
    print("Best:", prm)


if __name__ == "__main__":
    main()
