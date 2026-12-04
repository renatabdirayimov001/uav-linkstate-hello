"""Export the DEM squares used by the mountain scenarios as plain-text grids for ns-3.

The grid is cut exactly as sim.channel.TerrainMap does (centred square of side
area = 1000 * sqrt(N / 10) m), so the ns-3 and Python simulators see the same terrain.

Usage (Windows, from the repository root, with the stage 8 venv):
    .\\venv\\Scripts\\python.exe scripts\\export_terrain_grid.py
Output: ns3/terrain/terrain_<N>.txt   (first line: ny nx dy dx; then ny rows of nx heights)
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sim.channel import TerrainMap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dem", default=os.path.join(ROOT, "data", "dem", "chimyon_srtm30.tif"))
    ap.add_argument("--n", type=int, nargs="+", default=[10, 20, 30, 50])
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "ns3", "terrain")
    os.makedirs(out_dir, exist_ok=True)
    for n in a.n:
        area = 1000.0 * np.sqrt(n / 10.0)
        t = TerrainMap(a.dem, area)
        path = os.path.join(out_dir, f"terrain_{n}.txt")
        with open(path, "w") as fh:
            fh.write(f"{t.z.shape[0]} {t.z.shape[1]} {t.dy:.6f} {t.dx:.6f}\n")
            np.savetxt(fh, t.z, fmt="%.1f")
        print(f"N = {n:2d}: {t.z.shape[0]} x {t.z.shape[1]} cells, "
              f"height {t.z.min():.0f}-{t.z.max():.0f} m -> {path}")


if __name__ == "__main__":
    main()
