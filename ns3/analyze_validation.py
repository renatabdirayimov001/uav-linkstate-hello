"""Compare the ns-3 cross-validation with the Python simulator (stage 8).

Usage: python ns3/analyze_validation.py [--ns3 results/ns3_runs.csv] [--py results/stage8_runs.csv]
Prints, per scenario: mean metrics in both simulators, the method ranking agreement
(Spearman rho), paired Wilcoxon tests of the adaptive interval against every other method,
and the adaptive-vs-fixed-interval-curve test at equal HELLO overhead.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

P = "Proposed (adaptive T)"
FIXED = ["Proposed (fixed T = 1 s)", "Proposed (fixed T = 1.5 s)", "Proposed (fixed T = 2 s)"]
METRICS = ["pdr", "outage_%", "hello_Bps_per_node", "detect_delay_s", "false_down_%"]
SC = ["terrain", "n_uav", "speed"]


def curve_gap(g, metric):
    """Per seed: adaptive minus the fixed-T curve interpolated at the adaptive overhead."""
    out = []
    for _, r in g.groupby("seed"):
        f = r[r.method.isin(FIXED)].sort_values("hello_Bps_per_node")
        a = r[r.method == P]
        if len(f) < 2 or a.empty:
            continue
        h = a.hello_Bps_per_node.iloc[0]
        out.append(a[metric].iloc[0] - np.interp(h, f.hello_Bps_per_node, f[metric]))
    return np.array(out)


def boot_ci(x, n=4000):
    rng = np.random.default_rng(0)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3", default="results/ns3_runs.csv")
    ap.add_argument("--py", default="results/stage8_runs.csv")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    ns = pd.read_csv(a.ns3)
    try:
        py = pd.read_csv(a.py)
        py = py[(py.part.isin(["main", "sweep"])) & (py.mobility == "gauss_markov")]
    except FileNotFoundError:
        py = None

    for key, g in ns.groupby(SC):
        print(f"\n=== {key[0]} terrain, N = {key[1]}, {key[2]:g} m/s  ({g.seed.nunique()} seeds)")
        tab = g.groupby("method")[METRICS].mean()
        if py is not None:
            q = py[(py.terrain == key[0]) & (py.n_uav == key[1]) & (py.speed == key[2])]
            pt = q.groupby("method")[["pdr", "outage_%", "hello_Bps_per_node"]].mean()
            pt.columns = ["py_" + c for c in pt.columns]
            tab = tab.join(pt, how="left")
        print(tab.sort_values("hello_Bps_per_node").round(3).to_string())
        if py is not None and tab["py_pdr"].notna().sum() >= 4:
            t = tab.dropna(subset=["py_pdr"])
            rho = spearmanr(t.pdr, t.py_pdr).statistic
            rho_h = spearmanr(t.hello_Bps_per_node, t.py_hello_Bps_per_node).statistic
            print(f"ranking agreement ns-3 vs Python (Spearman): PDR {rho:.2f}, overhead {rho_h:.2f}")

        print("adaptive T minus other method (paired over seeds, Wilcoxon):")
        a_ = g[g.method == P].set_index("seed")
        for m in sorted(g.method.unique()):
            if m == P:
                continue
            b = g[g.method == m].set_index("seed")
            idx = a_.index.intersection(b.index)
            parts = []
            for met in ["pdr", "outage_%", "hello_Bps_per_node"]:
                d = a_.loc[idx, met] - b.loc[idx, met]
                p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                parts.append(f"{met} {d.mean():+.4f} (p={p:.1e})")
            print(f"  vs {m:28s} " + " | ".join(parts))

        for met in ["pdr", "outage_%"]:
            x = curve_gap(g, met)
            if len(x) > 5:
                lo, hi = boot_ci(x)
                p = wilcoxon(x).pvalue
                better = np.mean(x > 0 if met == "pdr" else x < 0) * 100
                print(f"adaptive vs fixed-T curve at equal overhead, {met}: {x.mean():+.4f} "
                      f"CI95 [{lo:+.4f}, {hi:+.4f}], better in {better:.0f} % of seeds, p = {p:.1e}")


if __name__ == "__main__":
    main()
