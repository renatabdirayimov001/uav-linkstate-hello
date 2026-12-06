"""Numbers of the stage-12 comparison (soft-signal baselines, two transition rules, ablation).

Run from the repository root:  python paper/stats_stage12.py  -> results/paper_numbers_stage12.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = "results/paper_numbers_stage12.txt"
K = ["n_uav", "speed", "terrain", "seed"]
MC, XL, XLA = "Timeout + soft penalties", "Proposed (fixed T = 1 s)", "Proposed (adaptive T)"
COLS = ["pdr", "hello_Bps_per_node", "control_Bps_per_node", "outage_%", "detect_censored_s",
        "false_down_%", "missed_down_%", "delay_p95_ms"]
rng = np.random.default_rng(12)
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def boot_ci(x, levels):
    g = x.groupby(level=levels).mean().values
    bs = [rng.choice(g, len(g)).mean() for _ in range(10000)]
    return np.percentile(bs, [2.5, 97.5])


def paired(P, a, b, levels, scale=100.0, label=""):
    x = ((P[a] - P[b]) * scale).dropna()
    lo, hi = boot_ci(x, levels)
    p = wilcoxon(x).pvalue if (x != 0).any() else 1.0
    out(f"  {label or a + ' - ' + b}: {x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], p = {p:.1e}, "
        f"higher in {(x > 0).sum()}/{len(x)}, n = {len(x)}")
    return x


def block(d, title, levels):
    out(f"\n=== {title}")
    tab = d.groupby("method")[[c for c in COLS if c in d.columns]].mean()
    out(tab.sort_values("pdr").round(4).to_string())
    P = d.pivot_table(index=K, columns="method", values="pdr")
    F = d.pivot_table(index=K, columns="method", values="false_down_%")
    M = d.pivot_table(index=K, columns="method", values="missed_down_%")
    D = d.pivot_table(index=K, columns="method", values="detect_censored_s")
    out("PDR differences (pp):")
    for a, b in [(MC, "Fixed HELLO 1 s"), (MC, XL), ("Kalman three-stage", "Fixed HELLO 1 s"),
                 (XL, "Fixed HELLO 1 s"), (MC, "Kalman three-stage"), (XL, "Kalman three-stage"),
                 (XL, "RFC 3626 hysteresis"), (MC, "RFC 3626 hysteresis"), ("NHDP + DAT metric", "Fixed HELLO 1 s"),
                 ("RFC 3626 + soft penalties", "RFC 3626 hysteresis")]:
        if a in P and b in P:
            paired(P, a, b, levels)
    out("Link-state metrics, XL minus MC:")
    for name, T in (("false down (pp)", F), ("missed down (pp)", M)):
        paired(T, XL, MC, levels, scale=1.0, label=name)
    paired(D, XL, MC, levels, scale=1.0, label="censored detection delay (s)")
    for name, T in (("false down MC - Fixed (pp)", F), ("missed down MC - Fixed (pp)", M)):
        paired(T, MC, "Fixed HELLO 1 s", levels, scale=1.0, label=name)
    paired(D, MC, "Fixed HELLO 1 s", levels, scale=1.0, label="detection delay MC - Fixed (s)")
    out("MC - XL by speed and terrain (pp):")
    x = (P[MC] - P[XL]) * 100
    out(x.groupby(level=["speed", "terrain"]).mean().round(2).to_string())
    return P


def main():
    a = pd.read_csv("results/stage10_runs.csv")
    b = pd.read_csv("results/stage12_runs.csv")
    py = pd.concat([a[a.part == "main"], b[b.part.isin(["main", "pen"])]])
    block(py, "Python main grid (180 scenarios)", ["n_uav", "speed", "terrain"])
    n3 = pd.read_csv("results/ns3_stage11_runs.csv")
    n3 = n3[n3.part.isin(["core", "fair"])]
    block(n3, "ns-3 core (8 scenarios x 20 seeds)", ["n_uav", "speed", "terrain"])

    out("\n=== Ablation with calibrated bound (80 paired runs)")
    ab = b[b.part == "abl"]
    P = ab.pivot_table(index=K, columns="method", values="pdr")
    full = "Abl2: full"
    tabs = {c: ab.pivot_table(index=K, columns="method", values=c)
            for c in ["detect_censored_s", "false_down_%", "missed_down_%"]}
    for m in sorted(P.columns):
        if m == full:
            continue
        x = (P[m] - P[full]) * 100
        row = f"  {m[6:]:32s} PDR {P[m].mean():.4f} dPDR {x.mean():+.2f} (p={wilcoxon(x).pvalue:.3f})"
        for c, T in tabs.items():
            y = T[m] - T[full]
            pv = wilcoxon(y).pvalue if (y != 0).any() else 1.0
            row += f" d{c} {y.mean():+.2f} (p={pv:.3f})"
        out(row)
    out(f"  full PDR {P[full].mean():.4f}")

    out("\n=== Tuning (training seeds)")
    t = pd.read_csv("results/stage12_tune_runs.csv")
    out(t.groupby(["method", "config"]).pdr.mean().round(4).to_string())
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(f"\n-> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
