"""Every number of the manuscript, version 2 (stage 10 Python runs, stage 11 ns-3 runs,
stage 10 AFAR re-evaluation and coverage). Usage: python paper/stats_v2.py
Output: printed tables (also saved to results/paper_numbers_v2.txt)."""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
pd.set_option("display.width", 250)
rng = np.random.default_rng(0)
B = 4000

ADAPT = "Proposed (adaptive T, own interval)"      # local estimate (the presented method)
REQ = "Proposed (adaptive T)"                       # requested-interval variant
T1 = "Proposed (fixed T = 1 s)"
ED = [f"Proposed (fixed T = {t} s, early degrade)" for t in ("1", "1.5", "2", "2.5", "3")]
PLAIN = [T1] + [f"Proposed (fixed T = {t} s)" for t in ("1.5", "2", "2.5", "3")]
BASES = ["OLSR (HELLO 2 s)", "EE-Hello", "OLSR-SLD", "Fixed HELLO 1 s",
         "Prediction-error (SFA-OLSR)", "LET-CDF", "Fuzzy beacon (ABNT)", "RFC 3626 hysteresis"]


def ci(x):
    x = np.asarray(x, float)
    bs = [rng.choice(x, len(x)).mean() for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])


def wp(x):
    x = np.asarray(x, float)
    return wilcoxon(x).pvalue if np.any(x != 0) else 1.0


def curve_gaps(df, meth, curve, keys, metric="pdr", x="hello_Bps_per_node"):
    a = df[df.method == meth].set_index(keys)
    out, idx = [], []
    for k, g in df[df.method.isin(curve)].groupby(keys):
        if k not in a.index or g.method.nunique() < 2:
            continue
        g = g.sort_values(x)
        r = a.loc[k]
        out.append(r[metric] - np.interp(r[x], g[x].values, g[metric].values))
        idx.append(k)
    return np.array(out), idx


def fmt_gap(g, scale=100):
    lo, hi = ci(g)
    return f"{g.mean() * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}] p={wp(g):.2g} n={len(g)}"


def main():
    d = pd.read_csv("results/stage10_runs.csv")
    n3 = pd.read_csv("results/ns3_stage11_runs.csv")
    PK = ["n_uav", "speed", "terrain", "mobility", "channel", "dt", "n_sources", "status_rate", "seed"]
    m = d[d.part == "main"]
    cols = ["pdr", "hello_Bps_per_node", "control_Bps_per_node", "outage_%", "detect_censored_s",
            "false_down_%", "missed_down_%", "delay_p95_ms"]
    print("=== T1 main grid (180 scenarios)")
    print(m.groupby("method")[cols].mean().loc[BASES + [T1, ADAPT, REQ]]
          .sort_values("hello_Bps_per_node").round(3).to_string())
    P = m.pivot_table(index=PK, columns="method", values=cols)
    print("\n=== pairwise (paired over 180)")
    for a, b in [(T1, "Fixed HELLO 1 s"), (T1, "RFC 3626 hysteresis"), (T1, "OLSR (HELLO 2 s)"),
                 (ADAPT, REQ)] + [(ADAPT, x) for x in BASES]:
        dp = P["pdr"][a] - P["pdr"][b]
        dh = P["hello_Bps_per_node"][a] / P["hello_Bps_per_node"][b] - 1
        dfd = P["false_down_%"][a] - P["false_down_%"][b]
        dd = P["detect_censored_s"][a] - P["detect_censored_s"][b]
        print(f"{a[:30]:30s} vs {b[:28]:28s} dPDR {dp.mean() * 100:+.2f} pp p={wp(dp):.2g} | "
              f"HELLO {dh.mean() * 100:+.1f}% p={wp(P['hello_Bps_per_node'][a] - P['hello_Bps_per_node'][b]):.2g} | "
              f"dFalse {dfd.mean():+.3f} pp (lower in {(dfd < 0).sum()}/{len(dfd)}) p={wp(dfd):.2g} | "
              f"dDetect {dd.mean():+.3f} s p={wp(dd):.2g}")
    fd = m.groupby("method")["false_down_%"].mean()
    print(f"false-down reduction T1 vs Fixed1: {100 * (1 - fd[T1] / fd['Fixed HELLO 1 s']):.1f}%")
    print("\n=== adaptive interval statistics (main grid)")
    print(m[m.method.isin([ADAPT, REQ])].groupby("method")[
        ["T_mean_s", "T_at_min_%", "T_at_max_%", "T_changes_per_node_min",
         "state_changes_per_link_min", "brk_already_%", "brk_missed_%"]].mean().round(2).to_string())
    print(m[m.method.isin([T1, "Fixed HELLO 1 s"])].groupby("method")[
        ["state_changes_per_link_min", "brk_already_%", "brk_missed_%", "detect_after_onset_s"]].mean().round(2))

    print("\n=== curve gaps, Python (sweep scenarios: v in 10, 20)")
    keys = ["n_uav", "speed", "terrain", "seed"]
    cur = pd.concat([m[m.speed.isin([10, 20])], d[d.part == "sweep"]])
    for meth in (ADAPT, REQ, "Proposed (adaptive T, legacy bound)"):
        for lab, cv in (("early-degrade curve", ED), ("plain curve", PLAIN)):
            g, idx = curve_gaps(cur, meth, cv, keys)
            go, _ = curve_gaps(cur, meth, cv, keys, metric="outage_%")
            print(f"{meth[:36]:36s} {lab:20s} PDR {fmt_gap(g)} | outage {fmt_gap(go, 1)}")
    g, idx = curve_gaps(cur, ADAPT, ED, keys)
    k = pd.DataFrame(idx, columns=keys).assign(gap=g * 100)
    for t, gg in k.groupby("terrain"):
        print(f"  {ADAPT} {t}: {gg.gap.mean():+.2f} p={wp(gg.gap):.2g}")
    print("  by N:", k.groupby("n_uav").gap.mean().round(2).to_dict())
    hz = cur[cur.method == ADAPT].hello_Bps_per_node.mean()
    print(f"  adaptive HELLO overhead in sweep scenarios: {hz:.1f} B/s/node")
    for part in ("a2a", "group"):
        p = d[d.part == part]
        g, idx = curve_gaps(p, REQ, [T1] + [f"Proposed (fixed T = {t} s)" for t in ("1.5", "2", "3")],
                            ["n_uav", "speed", "terrain", "channel", "seed"])
        print(f"{part}: requested-interval adaptive vs plain curve {fmt_gap(g)}")
        if part == "a2a":
            kk = pd.DataFrame(idx, columns=["n_uav", "speed", "terrain", "channel", "seed"]).assign(gap=g * 100)
            print("   per channel:", kk.groupby("channel").gap.mean().round(2).to_dict())
        print(p.groupby("method")[["pdr", "hello_Bps_per_node", "false_down_%"]].mean().round(3).to_string())

    print("\n=== stress (Python, 10 seeds, both terrains)")
    st = d[d.part == "stress"].copy()
    st["set"] = np.select([st.speed >= 30, st.n_uav == 50, st.mobility == "rwp",
                           st.mobility == "zigzag", st.n_sources == 8],
                          ["30-40 m/s", "N=50", "RWP", "zigzag", "8 src"], "other")
    t = st.pivot_table(index="method", columns="set", values="pdr").round(3)
    h = st.pivot_table(index="method", columns="set", values="hello_Bps_per_node").round(0)
    print(t.to_string()); print(h.to_string())
    SP = st.pivot_table(index=PK, columns="method", values="pdr")
    for a, b in [(REQ, "Fixed HELLO 1 s"), ("Proposed (adaptive T, speed cap)", REQ),
                 ("Proposed (adaptive T, speed cap)", "Fixed HELLO 1 s"), (T1, "Fixed HELLO 1 s")]:
        x = SP[a] - SP[b]
        print(f"stress {a} - {b}: {x.mean() * 100:+.2f} pp p={wp(x):.2g}")

    print("\n=== interval ablation and sensitivity (N=20, v 10/20, both terrains, paired with",
          REQ, ")")
    base = m[(m.n_uav == 20) & m.speed.isin([10, 20]) & (m.method == REQ)].set_index(keys)
    for part in ("iabl", "sens"):
        p = d[d.part == part]
        for meth, g in p.groupby("method"):
            g = g.set_index(keys).loc[base.index]
            dp = g.pdr - base.pdr
            dh = g.hello_Bps_per_node / base.hello_Bps_per_node - 1
            print(f"{meth:32s} PDR {g.pdr.mean():.3f} dPDR {dp.mean() * 100:+.2f} p={wp(dp):.2g} "
                  f"HELLO {g.hello_Bps_per_node.mean():.1f} ({dh.mean() * 100:+.1f}%) "
                  f"T_mean {g.T_mean_s.mean():.2f} Tmin% {g['T_at_min_%'].mean():.0f}")
    print(f"base {REQ}: PDR {base.pdr.mean():.3f} HELLO {base.hello_Bps_per_node.mean():.1f} "
          f"T_mean {base.T_mean_s.mean():.2f}")
    dt = d[d.part == "dt"].pivot_table(index=["seed", "method"], columns="dt", values="pdr")
    print("\n=== time step: mean |PDR(0.05)-PDR(0.1)| by method")
    print(dt.groupby("method").apply(lambda x: (x[0.05] - x[0.1]).mean() * 100).round(2).to_dict())
    rk = dt.groupby("method").mean()
    print("Spearman across methods dt 0.05 vs 0.1:", round(spearmanr(rk[0.05], rk[0.1])[0], 3))

    print("\n=== ns-3 stage 11")
    n3["scen"] = n3.terrain + "_" + n3.n_uav.astype(str) + "_" + n3.speed.astype(str)
    K3 = ["scen", "seed", "mobility", "status_rate", "n_sources"]
    c = n3[n3.part == "core"]
    c3 = ["pdr", "hello_Bps_per_node", "control_Bps_per_node", "outage_%", "detect_censored_s",
          "false_down_%", "delay_p95_ms"]
    print(c.groupby("method")[c3].mean().sort_values("hello_Bps_per_node").round(3).to_string())
    ED3 = [f"Proposed (fixed T = {t} s, early degrade)" for t in ("1", "1.5", "2", "3")]
    PL3 = [f"Proposed (fixed T = {t} s)" for t in ("1", "1.5", "2", "3")]
    for part in ("core", "oracle", "group", "load"):
        p = n3[n3.part == part]
        g, idx = curve_gaps(p, "Proposed (adaptive T)", ED3, K3)
        go, _ = curve_gaps(p, "Proposed (adaptive T)", ED3, K3, metric="outage_%")
        print(f"ns-3 {part}: vs early-degrade curve PDR {fmt_gap(g)} | outage {fmt_gap(go, 1)}")
        if part == "core":
            g2, _ = curve_gaps(p, "Proposed (adaptive T)", PL3, K3)
            print(f"   vs plain curve {fmt_gap(g2)}")
            kk = pd.DataFrame(idx, columns=K3).assign(gap=g * 100)
            kk["terrain"] = kk.scen.str.split("_").str[0]
            for t_, gg in kk.groupby("terrain"):
                print(f"   {t_}: {gg.gap.mean():+.2f} p={wp(gg.gap):.2g} n={len(gg)}")
            print("   per scenario:", kk.groupby("scen").gap.mean().round(2).to_dict())
    CP = c.pivot_table(index=K3, columns="method", values=["pdr", "false_down_%", "hello_Bps_per_node"])
    for a, b in [("Proposed (fixed T = 1 s)", "Fixed HELLO 1 s"),
                 ("Proposed (fixed T = 1 s)", "RFC 3626 hysteresis"),
                 ("Proposed (adaptive T)", "OLSR-SLD"), ("Proposed (adaptive T)", "Fixed HELLO 1 s")]:
        dp = CP["pdr"][a] - CP["pdr"][b]
        dfd = CP["false_down_%"][a] - CP["false_down_%"][b]
        dh = CP["hello_Bps_per_node"][a] / CP["hello_Bps_per_node"][b] - 1
        print(f"ns-3 core {a} vs {b}: dPDR {dp.mean() * 100:+.2f} p={wp(dp):.2g}; dFalse {dfd.mean():+.2f} pp "
              f"p={wp(dfd):.2g}; HELLO {dh.mean() * 100:+.1f}%")
    for part in ("speed", "group", "load"):
        print(f"--- ns-3 {part}")
        print(n3[n3.part == part].groupby("method")[["pdr", "hello_Bps_per_node", "false_down_%",
                                                     "outage_%"]].mean().round(3).to_string())
    # ns-3 vs Python rank agreement in the 8 core cells
    common = ["Fixed HELLO 1 s", "OLSR-SLD", "Fuzzy beacon (ABNT)", "RFC 3626 hysteresis", T1]
    rhos = []
    for (terr, n, v), g in c.groupby(["terrain", "n_uav", "speed"]):
        py = m[(m.terrain == terr) & (m.n_uav == n) & (m.speed == v)]
        a3 = g[g.method.isin(common + ["Proposed (adaptive T)"])].groupby("method").pdr.mean()
        ap = py[py.method.isin(common + [ADAPT])].groupby("method").pdr.mean().rename(
            {ADAPT: "Proposed (adaptive T)"})
        rhos.append(spearmanr(a3.sort_index(), ap.sort_index())[0])
    print("Spearman ns-3 vs Python PDR ranking per core cell:", np.round(rhos, 2))
    r9 = pd.read_csv("results/ns3_runs.csv").groupby("method").pdr.mean()
    rr = n3[n3.part == "realism"].groupby("method").pdr.mean()
    print("realism - stage 9 PDR (pp):", ((rr - r9) * 100).round(2).to_dict(),
          "Spearman", round(spearmanr(rr.sort_index(), r9.sort_index())[0], 3))

    print("\n=== AFAR (stage 10 traces, held-out flights) and LOTO")
    print(pd.read_csv("results/stage10_traces.csv").round(3).to_string())
    lo = pd.read_csv("results/stage10_loto.csv")
    print(lo.groupby("method").apply(lambda x: pd.Series(dict(
        breaks=x.breaks.sum(), already=100 * x.already.sum() / x.breaks.sum(),
        det=100 * x.detected.sum() / x.breaks.sum(), cens=x.cens_sum.sum() / x.breaks.sum(),
        after=x.after_sum.sum() / max(x.after_n.sum(), 1),
        fa=(x.fa_per_min * x.dur).sum() / x.dur.sum(),
        wrong=(x.wrong_pct * x.dur).sum() / x.dur.sum()))).round(3).to_string())
    print("\n=== coverage"); print(pd.read_csv("results/stage10_coverage.csv").round(3).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    open("results/paper_numbers_v2.txt", "w").write(buf.getvalue())
    print(buf.getvalue())
