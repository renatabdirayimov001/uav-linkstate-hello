"""Calibrate the air-to-air channel from the AERPAW measurements.

Input : data/raw/a2a.csv from the AERPAW A2A dataset (columns time_s,
        uav2uav_dist, received_power_dbm), or data/processed/a2a.csv with
        columns time, d, prx_db
Output: results/channel_params.csv, figures/channel_calibration.png

Model : Prx(d) = P0 - 10 n log10(d / 1 m) + X_sigma, plus Rician small-scale fading.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import os

IN_CSV = "data/raw/a2a.csv" if os.path.exists("data/raw/a2a.csv") else "data/processed/a2a.csv"
RENAME = {"time_s": "time", "uav2uav_dist": "d", "received_power_dbm": "prx_db"}
MIN_DIST_M = 5.0          # drop near-field samples
WIN = 50                  # samples per window for the Rician K estimate

df = pd.read_csv(IN_CSV).rename(columns=RENAME).dropna(subset=["d", "prx_db"])
df = df[df.d > MIN_DIST_M].sort_values("time").reset_index(drop=True)

# 1) Log-distance path loss
x = 10 * np.log10(df.d.values)
fit = stats.linregress(x, df.prx_db.values)
n, p0 = -fit.slope, fit.intercept
df["res"] = df.prx_db - (p0 - n * x)
sigma = df.res.std()

# 2) Shadowing decorrelation distance along the flight path
path_step = np.abs(np.diff(df.d.values, prepend=df.d.values[0]))
r = df.res.values - df.res.mean()
lags = np.arange(1, min(2000, len(r) // 2))
ac = np.array([np.corrcoef(r[:-k], r[k:])[0, 1] for k in lags])
below = np.where(ac < np.exp(-1))[0]
k_e = lags[below[0]] if below.size else lags[-1]
step_m = np.median(path_step[path_step > 0]) if (path_step > 0).any() else np.nan
d_corr = step_m * k_e

# 3) Rician K factor, moment method on local windows (Greenstein et al.)
p_lin = 10 ** (df.res.values / 10)
ks = []
for i in range(0, len(p_lin) - WIN, WIN):
    w = p_lin[i:i + WIN]
    gamma = w.var() / w.mean() ** 2
    if 0 < gamma < 1:
        ks.append(np.sqrt(1 - gamma) / (1 - np.sqrt(1 - gamma)))
k_lin = float(np.median(ks)) if ks else np.nan

out = pd.DataFrame([{
    "n": n, "P0_dB": p0, "sigma_dB": sigma, "d_corr_m": d_corr,
    "K_lin": k_lin, "K_dB": 10 * np.log10(k_lin) if k_lin > 0 else np.nan,
    "R2": fit.rvalue ** 2, "N_samples": len(df),
}])
out.to_csv("results/channel_params.csv", index=False)
print(out.T.to_string(header=False))

# Figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(df.d, df.prx_db, s=2, alpha=0.3)
dd = np.linspace(df.d.min(), df.d.max(), 200)
ax[0].plot(dd, p0 - 10 * n * np.log10(dd), "r", label=f"n = {n:.2f}")
ax[0].set_xscale("log")
ax[0].set_xlabel("Distance (m)")
ax[0].set_ylabel("Received power (dB)")
ax[0].legend()
ax[1].hist(df.res, 60, density=True)
ax[1].set_xlabel("Residual (dB)")
ax[1].set_title(f"Shadowing, σ = {sigma:.2f} dB")
ax[2].plot(df.time - df.time.min(), df.prx_db, lw=0.5)
ax[2].set_xlabel("Time (s)")
ax[2].set_ylabel("Received power (dB)")
plt.tight_layout()
plt.savefig("figures/channel_calibration.png", dpi=200)
print("Saved figures/channel_calibration.png")
