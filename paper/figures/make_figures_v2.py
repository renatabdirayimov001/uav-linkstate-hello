"""Data figures of the manuscript, version 2 (run from the repository root).

    python paper/figures/make_figures_v2.py

Inputs: results/stage10_runs.csv, results/ns3_stage11_runs.csv, results/stage10_traces*.csv,
results/stage10_coverage_calib.csv (or the calibration table embedded below if absent).
Outputs: paper/figures/fig_pareto.pdf, fig_gaps.pdf, fig_afar.pdf, fig_coverage.pdf.
fig_terrain.pdf and fig_trace.pdf are produced by make_figures.py (they need the DEM and AFAR).
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "paper", "figures"))
from make_figures import BLUE, ORANGE, GRAY, INK, INK2, ci95, OUT  # noqa: E402,F401
sys.path.insert(0, os.path.join(os.getcwd(), "paper"))
from stats_v2 import curve_gaps  # noqa: E402

SHORT = {"EE-Hello": "EE-Hello", "OLSR (HELLO 2 s)": "OLSR 2 s", "OLSR-SLD": "OLSR-SLD",
         "LET-CDF": "LET-CDF", "Fixed HELLO 1 s": "Fixed 1 s", "RFC 3626 hysteresis": "RFC 3626 hyst.",
         "Prediction-error (SFA-OLSR)": "SFA-OLSR style", "Fuzzy beacon (ABNT)": "ABNT style",
         "Kalman three-stage": "Kalman 3-stage", "Timeout + soft penalties": "4S-MC"}
BMARK = {"EE-Hello": ("v", "#9a9a9a"), "OLSR (HELLO 2 s)": ("^", "#9a9a9a"), "OLSR-SLD": ("D", "#5f5f5f"),
         "LET-CDF": ("P", "#9a9a9a"), "Fixed HELLO 1 s": ("X", "#3d3d3d"),
         "RFC 3626 hysteresis": ("*", "#7a2f8f"),
         "Prediction-error (SFA-OLSR)": ("<", "#c46b2b"), "Fuzzy beacon (ABNT)": (">", "#8a4a1c"),
         "Kalman three-stage": ("h", "#2a7f62"), "Timeout + soft penalties": ("o", "#c0392b")}
ED = [f"Proposed (fixed T = {t} s, early degrade)" for t in ("1", "1.5", "2", "2.5", "3")]


def panel(ax, g, adapt, title):
    m = g.groupby("method").agg(pdr=("pdr", "mean"), h=("hello_Bps_per_node", "mean"), e=("pdr", ci95))
    f = m.loc[[x for x in ED if x in m.index]].sort_values("h")
    ax.plot(f.h, 100 * f.pdr, "-", color=BLUE, lw=1.2, alpha=0.55, zorder=2)
    ax.errorbar(f.h, 100 * f.pdr, yerr=100 * f.e, fmt="o", ms=4, color="white", mec=BLUE, mew=1.1,
                ecolor=BLUE, elinewidth=0.8, zorder=3, label="4S-XL, fixed T")
    for meth, r in f.iterrows():
        lab = meth.split("= ")[1].split(",")[0]
        ax.annotate(lab, (r.h, 100 * r.pdr), xytext=(0, -11) if lab == "1 s" else (4, -9),
                    textcoords="offset points", fontsize=6, color=BLUE,
                    ha="center" if lab == "1 s" else "left")
    r = m.loc[adapt]
    ax.errorbar(r.h, 100 * r.pdr, yerr=100 * r.e, fmt="s", ms=6.5, color=BLUE, mec="white", mew=0.8,
                elinewidth=1, zorder=4, label="4S-XL, adaptive T")
    for meth, (mk, col) in BMARK.items():
        if meth not in m.index:
            continue
        r = m.loc[meth]
        ax.errorbar(r.h, 100 * r.pdr, yerr=100 * r.e, fmt=mk, ms=6 if mk in "*o" else 5, color=col,
                    mec="white", mew=0.6, elinewidth=0.9, ecolor="#b0b0b0", zorder=2, label=SHORT[meth])
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("HELLO overhead (bytes/s per node)")


def fig_pareto(d, n3):
    s12 = "results/stage12_runs.csv"
    if os.path.exists(s12):
        d = pd.concat([d, pd.read_csv(s12).query("part == 'main'")])
    m = d[(d.part == "main") & d.speed.isin([10, 20])]
    py = pd.concat([m, d[d.part == "sweep"]])
    py = py[py.method.isin(ED + list(BMARK) + ["Proposed (adaptive T, own interval)"])]
    c = n3[n3.part.isin(["core", "fair"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    A = "Proposed (adaptive T, own interval)"
    panel(axes[0], py[py.terrain == "flat"], A, "(a) Python, flat")
    panel(axes[1], py[py.terrain == "mountain"], A, "(b) Python, mountain (SRTM)")
    panel(axes[2], c, "Proposed (adaptive T)", "(c) ns-3, 802.11a (8 scenarios)")
    axes[0].set_ylabel("Packet delivery ratio (%)")
    h, lab = axes[2].get_legend_handles_labels()
    h0, l0 = axes[0].get_legend_handles_labels()
    for hh, ll in zip(h0, l0):
        if ll not in lab:
            h.append(hh)
            lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=6.5, bbox_to_anchor=(0.5, -0.03),
               handletextpad=0.3, columnspacing=1.1)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.13, 1, 1))
    fig.savefig(f"{OUT}/fig_pareto.pdf")
    plt.close(fig)


def fig_gaps(d, n3):
    rows = []
    keys = ["n_uav", "speed", "terrain", "seed"]
    cur = pd.concat([d[(d.part == "main") & d.speed.isin([10, 20])], d[d.part == "sweep"]])
    for lab, meth in [("Python, main grid\n(local estimate)", "Proposed (adaptive T, own interval)"),
                      ("Python, main grid\n(requested interval)", "Proposed (adaptive T)")]:
        rows.append((lab, curve_gaps(cur, meth, ED, keys)[0], GRAY))
    plain = ["Proposed (fixed T = 1 s)"] + [f"Proposed (fixed T = {t} s)" for t in ("1.5", "2", "3")]
    for part, lab, terr in [("a2a", "Python, air-to-air\nchannels", None),
                            ("group", "Python, group\nmobility, flat", "flat"),
                            ("group", "Python, group\nmobility, mountain", "mountain")]:
        p = d[d.part == part]
        if terr:
            p = p[p.terrain == terr]
        rows.append((lab, curve_gaps(p, "Proposed (adaptive T)", plain, keys + ["channel"])[0], GRAY))
    n3 = n3.copy()
    n3["scen"] = n3.terrain + "_" + n3.n_uav.astype(str) + "_" + n3.speed.astype(str)
    K3 = ["scen", "seed", "mobility", "status_rate", "n_sources"]
    ED3 = [x for x in ED if "2.5" not in x]
    c = n3[n3.part.isin(["core", "fair"])]
    for lab, sub in [("ns-3, flat", c[c.terrain == "flat"]), ("ns-3, mountain", c[c.terrain == "mountain"]),
                     ("ns-3, mountain,\noracle misses", n3[n3.part == "oracle"]),
                     ("ns-3, 8 sources,\n4-16 pkt/s", n3[n3.part == "load"]),
                     ("ns-3, group\nmobility", n3[n3.part == "group"])]:
        rows.append((lab, curve_gaps(sub, "Proposed (adaptive T)", ED3, K3)[0], BLUE))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.6, 3.9))
    for i, (lab, g, col) in enumerate(rows):
        g = 100 * np.asarray(g)
        bs = [rng.choice(g, len(g)).mean() for _ in range(3000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        y = len(rows) - 1 - i
        L, H = -1.6, 1.6
        ax.plot([max(lo, L), min(hi, H)], [y, y], color=col, lw=1.6)
        for edge, sgn in ((lo, -1), (hi, 1)):
            if (sgn < 0 and edge < L) or (sgn > 0 and edge > H):
                ax.annotate("", xy=(sgn * 1.6, y), xytext=(sgn * 1.35, y),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
        ax.plot(g.mean(), y, "o", color=col, ms=5, mec="white", mew=0.6)
        txt = f"{g.mean():+.2f}" + (f"  [{lo:+.1f}, {hi:+.1f}]" if (lo < L or hi > H) else "")
        ax.text(min(hi, H) + 0.08, y, txt, va="center", fontsize=6.3, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=6.5)
    ax.set_xlabel("$\\Delta$PDR vs fixed-interval curve at equal overhead (pp)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-1.7, 2.6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_gaps.pdf")
    plt.close(fig)


def fig_afar():
    t = pd.read_csv("results/stage10_traces.csv").set_index("method")
    order = ["Timeout k=2", "Timeout k=3", "Timeout k=5", "RFC 3626 hysteresis", "Proposed, T=1 s",
             "Proposed, adaptive"]
    lab = ["Timeout\nk = 2", "Timeout\nk = 3", "Timeout\nk = 5", "RFC 3626\nhysteresis",
           "Proposed\nT = 1 s", "Proposed\nadaptive"]
    t = t.loc[order]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    x = np.arange(len(order))
    a1.bar(x, t.already_down_pct, color="#bcd4f0", label="already down at onset")
    a1.bar(x, t.detected_after_onset_pct, bottom=t.already_down_pct, color=BLUE, label="detected after onset")
    a1.bar(x, t.missed_pct, bottom=t.already_down_pct + t.detected_after_onset_pct, color=ORANGE,
           label="missed")
    for i, v in enumerate(t.delay_after_onset_s):
        a1.text(i, 101, f"{v:.1f} s", ha="center", fontsize=6, color=INK2)
    a1.set_xticks(x, lab, fontsize=6.3)
    a1.set_ylim(0, 112)
    a1.set_ylabel("Share of the 61 breaks (%)")
    a1.set_title("(a) Break outcomes (label: delay after onset)", loc="left", color=INK)
    a1.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, -0.02))
    a1.grid(axis="x", visible=False)
    ci = t.fa_per_min_ci.str.strip("[]").str.split(",", expand=True).astype(float)
    a2.bar(x, t.fa_per_min, color=[GRAY] * 4 + [BLUE] * 2, alpha=0.9)
    a2.errorbar(x, t.fa_per_min, yerr=[t.fa_per_min - ci[0], ci[1] - t.fa_per_min], fmt="none",
                ecolor=INK, lw=0.9, capsize=2)
    a2.set_xticks(x, lab, fontsize=6.3)
    a2.set_ylabel("False alarms per minute")
    a2.set_title("(b) False alarms (95% CI, flight bootstrap)", loc="left", color=INK)
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{OUT}/fig_afar.pdf")
    plt.close(fig)


CALIB = pd.DataFrame({"sigma_man": [0, 1, 2, 3, 4, 5, 6],
                      "kin_cov": [0.838, 0.862, 0.911, 0.950, 0.973, 0.989, 0.996],
                      "chan_cov": [0.810, 0.813, 0.830, 0.851, 0.876, 0.897, 0.916],
                      "clip_active": [0.331, 0.329, 0.334, 0.352, 0.377, 0.412, 0.455]})


def fig_coverage():
    p = "results/stage10_coverage_calib.csv"
    c = pd.read_csv(p) if os.path.exists(p) else CALIB
    c = c[c.sigma_man.astype(str) != "legacy"].astype(float)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(c.sigma_man, 100 * c.kin_cov, "o-", color=BLUE, ms=4, label="kinematic lifetime")
    ax.plot(c.sigma_man, 100 * c.chan_cov, "s-", color=ORANGE, ms=4, label="channel lifetime")
    ax.plot(c.sigma_man, 100 * c.clip_active, "^--", color=GRAY, ms=4, label="clip at $T_{\\min}$ active")
    ax.axhline(95, color=INK2, lw=0.7, ls=":")
    ax.text(0.05, 95.8, "design level 95%", fontsize=6, color=INK2)
    ax.axvline(4, color=INK2, lw=0.6, ls="--")
    ax.set_xlabel("Manoeuvre term $\\sigma_{\\mathrm{man}}$ (m/s)")
    ax.set_ylabel("Share of probes (%)")
    ax.set_ylim(25, 102)
    ax.legend(fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_coverage.pdf")
    plt.close(fig)


if __name__ == "__main__":
    d = pd.read_csv("results/stage10_runs.csv")
    n3 = pd.read_csv("results/ns3_stage11_runs.csv")
    fig_pareto(d, n3)
    fig_gaps(d, n3)
    fig_afar()
    fig_coverage()
    print("figures written to", OUT)
