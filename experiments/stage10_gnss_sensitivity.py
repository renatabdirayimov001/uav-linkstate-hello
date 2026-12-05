"""Stage 10 (revision): sensitivity of the coverage of the calibrated lifetime bound
(sigma_man fixed at its calibrated value) to the GNSS position error and to the velocity
source (Doppler radial-speed error 0.5 m/s, or finite differences of positions over 1 s).
Flat swarms of 20 UAVs at 10 and 20 m/s, test seeds.

Usage: python experiments/stage10_gnss_sensitivity.py [--seeds 2] [--workers 2]
Output: results/stage10_gnss_sensitivity.csv
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage10_coverage as C  # noqa: E402


def run(job):
    gps, vel, v, seed = job
    import sim.network as N
    base = N.SimConfig
    N.SimConfig = lambda **kw: base(gps_sigma=gps, vel_source=vel, **kw)
    try:
        rows = C.simulate(("flat", v, seed))
    finally:
        N.SimConfig = base
    for r in rows:
        r.update(gps=gps, vel=vel)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    a = ap.parse_args()
    from sim_methods import revision_params
    sm = revision_params()["sigma_man"]
    settings = [(1.0, "doppler"), (3.0, "doppler"), (5.0, "doppler"), (3.0, "fd")]
    jobs = [(g, vel, v, s) for g, vel in settings for v in (10, 20) for s in range(a.seeds)]
    with Pool(a.workers) as p:
        df = pd.DataFrame(sum(p.map(run, jobs), []))
    out = []
    for (g, vel), d in df.groupby(["gps", "vel"]):
        st = C.stats(d, C.l_low(d, sm))
        out.append(dict(gps_sigma=g, velocity=vel, sigma_v_total=float(np.hypot(d.sig_vr.iloc[0], sm)), **st))
    res = pd.DataFrame(out)
    print(res.round(3).to_string(index=False))
    res.to_csv("results/stage10_gnss_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
