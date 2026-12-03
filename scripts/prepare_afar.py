"""Merge the AERPAW AFAR 2023 testbed logs into one CSV and fit the A2G channel.

Usage:
    python scripts/prepare_afar.py "data/raw/AFAR  2023_SigMF"

Output:
    data/processed/afar.csv           (time, team, loc, x, y, h, d, p_dbm, quality, valid)
    results/channel_params_afar.csv   (path-loss exponent, shadowing sigma per location)

Notes:
    - Transmitter = ground rover (UGV) at the true location of each run (from main.m).
    - Receiver = UAV; height is relative to take-off, rover antenna assumed at 1.5 m.
    - A sample is valid when quality >= 70 (threshold used by the dataset authors).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/raw/AFAR  2023_SigMF"
ROVER = {1: (35.72806709, -78.69730398),
         2: (35.72911779, -78.69918128),
         3: (35.72985129, -78.69711002)}
Q_TH, H_RX = 70.0, 1.5

parts = []
for run in sorted(glob.glob(os.path.join(ROOT, "*", "testbed", "loc*"))):
    team, loc = run.split(os.sep)[-3], int(run[-1])
    logs = os.path.join(run, "logs")
    try:
        gps = pd.read_csv(f"{logs}/log.csv", header=None, names=["lon", "lat", "alt", "t"])
        pw = pd.read_csv(f"{logs}/power_log.csv", header=None, names=["t", "p_dbm"])
        ql = pd.read_csv(f"{logs}/quality_log.csv", header=None, names=["t", "quality"])
    except FileNotFoundError:
        print(f"skip {team}/loc{loc}: missing log")
        continue
    lat0, lon0 = ROVER[loc]
    gx = (gps.lon - lon0) * 111320 * np.cos(np.radians(lat0))
    gy = (gps.lat - lat0) * 110540
    gh = gps.alt - gps.alt.iloc[0]
    df = pw.sort_values("t")
    df = df[(df.t >= gps.t.min()) & (df.t <= gps.t.max())].copy()
    df["quality"] = np.interp(df.t, ql.t, ql.quality)
    df["x"] = np.interp(df.t, gps.t, gx)
    df["y"] = np.interp(df.t, gps.t, gy)
    df["h"] = np.interp(df.t, gps.t, gh)
    df["d"] = np.sqrt(df.x ** 2 + df.y ** 2 + (df.h - H_RX) ** 2)
    df["team"], df["loc"] = team, loc
    df["time"] = df.t - df.t.min()
    df["valid"] = (df.quality >= Q_TH) & (df.p_dbm.between(-100, 40))
    parts.append(df)

data = pd.concat(parts, ignore_index=True)
os.makedirs("data/processed", exist_ok=True)
cols = ["time", "t", "team", "loc", "x", "y", "h", "d", "p_dbm", "quality", "valid"]
data[cols].to_csv("data/processed/afar.csv", index=False)
print(f"{len(data)} samples from {len(parts)} flights, d = {data.d.min():.0f}-{data.d.max():.0f} m")

fit_set = data[data.valid & (data.d > 20) & (data.h > 10)]
rows = []
for name, g in [("all", fit_set)] + [(f"loc{k}", v) for k, v in fit_set.groupby("loc")]:
    x = 10 * np.log10(g.d)
    f = stats.linregress(x, g.p_dbm)
    res = g.p_dbm - (f.intercept + f.slope * x)
    rows.append({"set": name, "n": -f.slope, "P0_dB": f.intercept,
                 "sigma_dB": res.std(), "R2": f.rvalue ** 2, "N": len(g)})
out = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
out.to_csv("results/channel_params_afar.csv", index=False)
print(out.round(2).to_string(index=False))
