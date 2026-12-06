"""Generate the data figures of the paper (run from the repository root).

    python paper/figures/make_figures.py

Inputs: results/stage8_runs.csv, results/ns3_runs.csv, data/processed/afar.csv, results/stage3_best_params.json,
data/dem/chimyon_srtm30.tif. Outputs: paper/figures/*.pdf
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LightSource

sys.path.insert(0, os.getcwd())
OUT = "paper/figures"
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.bbox": "tight",
                     "pdf.fonttype": 42})

SHORT = {"EE-Hello": "EE-Hello", "OLSR (HELLO 2 s)": "OLSR 2 s", "OLSR-SLD": "OLSR-SLD",
         "LET-CDF": "LET-CDF", "Fixed HELLO 1 s": "Fixed 1 s",
         "Prediction-error (SFA-OLSR)": "SFA-OLSR style", "Fuzzy beacon (ABNT)": "ABNT style",
         "Proposed (fixed T = 1 s)": "Proposed, T = 1 s", "Proposed (adaptive T)": "Proposed, adaptive",
         "Proposed (terrain-aware adaptive T)": "Proposed, terrain-aware"}


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


FIXED = ["Proposed (fixed T = 1 s)", "Proposed (fixed T = 1.5 s)", "Proposed (fixed T = 2 s)",
         "Proposed (fixed T = 2.5 s)", "Proposed (fixed T = 3 s)"]
PA = "Proposed (adaptive T)"
BASE = ["EE-Hello", "OLSR (HELLO 2 s)", "OLSR-SLD", "LET-CDF", "Fixed HELLO 1 s",
        "Prediction-error (SFA-OLSR)", "Fuzzy beacon (ABNT)"]


def sweep_set(d):
    """Stage 8 runs restricted to the fixed-interval sweep scenarios (10 and 20 m/s)."""
    sw = d[d.part == "sweep"]
    sc = sw[["n_uav", "speed", "terrain"]].drop_duplicates()
    mm = d[(d.part == "main")].merge(sc)
    return pd.concat([sw, mm])


def curve_gap(g, fixed, met="pdr"):
    out = []
    for k, r in g.groupby(["terrain", "n_uav", "speed", "seed"]):
        f = r[r.method.isin(fixed)].sort_values("hello_Bps_per_node")
        a = r[r.method == PA]
        if len(f) >= 2 and len(a):
            out.append(dict(terrain=k[0], n_uav=k[1], speed=k[2], seed=k[3],
                            v=a[met].iloc[0] - np.interp(a.hello_Bps_per_node.iloc[0], f.hello_Bps_per_node, f[met])))
    return pd.DataFrame(out)


BMARK = {"EE-Hello": ("v", "#9a9a9a"), "OLSR (HELLO 2 s)": ("^", "#9a9a9a"), "OLSR-SLD": ("D", "#5f5f5f"),
         "LET-CDF": ("P", "#9a9a9a"), "Fixed HELLO 1 s": ("X", "#3d3d3d"),
         "Prediction-error (SFA-OLSR)": ("<", "#c46b2b"), "Fuzzy beacon (ABNT)": (">", "#8a4a1c")}


def _panel(ax, g, fixed, title, offs=None):
    m = g.groupby("method").agg(pdr=("pdr", "mean"), h=("hello_Bps_per_node", "mean"), e=("pdr", ci95))
    f = m.loc[[x for x in fixed if x in m.index]].sort_values("h")
    ax.plot(f.h, 100 * f.pdr, "-", color=BLUE, lw=1.2, alpha=0.55, zorder=2)
    ax.errorbar(f.h, 100 * f.pdr, yerr=100 * f.e, fmt="o", ms=4, color="white", mec=BLUE, mew=1.1,
                ecolor=BLUE, elinewidth=0.8, zorder=3, label="Proposed estimator, fixed T")
    for meth, r in f.iterrows():
        lab = meth.split("= ")[1].rstrip(")")
        ax.annotate(lab, (r.h, 100 * r.pdr), xytext=(0, -11) if lab == "1 s" else (4, -9),
                    textcoords="offset points", fontsize=6, color=BLUE, ha="center" if lab == "1 s" else "left")
    r = m.loc[PA]
    ax.errorbar(r.h, 100 * r.pdr, yerr=100 * r.e, fmt="s", ms=6.5, color=BLUE, mec="white", mew=0.8,
                elinewidth=1, zorder=4, label="Proposed, adaptive T")
    for meth in BASE:
        if meth not in m.index:
            continue
        r = m.loc[meth]
        mk, col = BMARK[meth]
        ax.errorbar(r.h, 100 * r.pdr, yerr=100 * r.e, fmt=mk, ms=5, color=col, mec="white", mew=0.6,
                    elinewidth=0.9, ecolor="#b0b0b0", zorder=2, label=SHORT[meth])
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("HELLO overhead (bytes/s per node)")


def fig_pareto(d, ns):
    s8 = sweep_set(d)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.05))
    _panel(axes[0], s8[s8.terrain == "flat"], FIXED, "(a) Python, flat")
    _panel(axes[1], s8[s8.terrain == "mountain"], FIXED, "(b) Python, mountain (SRTM)")
    _panel(axes[2], ns, FIXED[:3], "(c) ns-3, 802.11a (3 scenarios)")
    axes[0].set_ylabel("Packet delivery ratio (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/fig_pareto.pdf")


def fig_heatmap(d, ns):
    s8 = sweep_set(d)
    g = curve_gap(s8, FIXED)
    cell = (100 * g.groupby(["terrain", "n_uav", "speed"]).v.mean()).unstack(2)
    cmap = LinearSegmentedColormap.from_list("div", ["#d6342f", "#efefef", "#1b64be"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    im = a1.imshow(cell.values, cmap=cmap, vmin=-2.2, vmax=2.2, aspect="auto")
    for (i, j), v in np.ndenumerate(cell.values):
        a1.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 1.5 else INK)
    a1.set_xticks(range(cell.shape[1]), [f"{int(c)} m/s" for c in cell.columns])
    a1.set_yticks(range(len(cell)), [f"{'Flat' if t == 'flat' else 'Mountain'}, N = {n}" for t, n in cell.index])
    a1.grid(False)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.axhline(2.5, color="white", lw=2)
    a1.set_title("(a) Python: adaptive T minus fixed-T curve", loc="left", color=INK)
    cb = fig.colorbar(im, ax=a1, fraction=0.05, pad=0.03)
    cb.set_label("$\\Delta$PDR (pp)")
    cb.outline.set_visible(False)
    gn = curve_gap(ns, FIXED[:3])
    gp = g
    labels, xs = [], np.arange(3)
    scen = [("flat", 20, 10.0), ("flat", 30, 20.0), ("mountain", 20, 20.0)]
    for k, (t, n, v) in enumerate(scen):
        for off, src, col, lab in [(-0.17, gp, GRAY, "Python (10 seeds)"), (0.17, gn, BLUE, "ns-3 (20 seeds)")]:
            x = 100 * src[(src.terrain == t) & (src.n_uav == n) & (src.speed == v)].v.values
            a2.bar(k + off, x.mean(), width=0.32, color=col, alpha=0.85, label=lab if k == 0 else None)
            a2.errorbar(k + off, x.mean(), yerr=1.96 * x.std(ddof=1) / np.sqrt(len(x)), color=INK, lw=0.9, capsize=2)
        labels.append(f"{'Flat' if t == 'flat' else 'Mountain'}\nN = {n}, {v:g} m/s")
    a2.axhline(0, color=INK2, lw=0.7)
    a2.set_xticks(xs, labels)
    a2.set_ylabel("$\\Delta$PDR vs fixed-T curve (pp)")
    a2.set_title("(b) Same scenarios in Python and ns-3 (95% CI)", loc="left", color=INK)
    a2.legend(loc="upper left", fontsize=6.5)
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{OUT}/fig_heatmap.pdf")


def fig_trace():
    from estimator.link_state import (FourStateEstimator, TimeoutEstimator, TimeoutSoftEstimator, BROKEN,
                                      DEGRADING, RECOVERING, STABLE)
    from experiments.stage3_real_traces import eval_window, run_flight
    cfg = json.load(open("results/stage3_best_params.json"))
    data = pd.read_csv("data/processed/afar.csv")
    g = eval_window(data[(data.team == 301) & (data["loc"] == 2)])
    t0 = g.time.iloc[0]
    logs = {"Timeout (k = 3)": run_flight(g, TimeoutEstimator(k=3, t_fixed=1.0)),
            "4S-MC": run_flight(g, TimeoutSoftEstimator(4, 1.0)),
            "4S-XL, T = 1 s": run_flight(g, FourStateEstimator(cfg["rss_th"], cfg["r_eff"], t_fixed=1.0, **cfg["proposed"]))}
    win = (95, 300)
    sel = (g.time - t0 >= win[0]) & (g.time - t0 <= win[1])
    gg = g[sel]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.2, 1.5], hspace=0.12))
    tt = gg.time - t0
    a1.plot(tt[gg.valid], gg.p_dbm[gg.valid], ".", ms=1.2, color=BLUE, alpha=0.5, rasterized=True)
    from experiments.stage3_real_traces import runs as _runs
    for a, b in _runs(~g.valid.values, g.time.values):
        if b - a >= 4.0 and win[0] <= a - t0 <= win[1]:
            a1.axvspan(a - t0, min(b - t0, win[1]), color="#d6342f", alpha=0.13, lw=0)
    a1.axhline(cfg["rss_th"], color=INK2, lw=0.8, ls="--")
    a1.text(win[0] + 2, cfg["rss_th"] + 1.0, "decoding threshold", fontsize=6.5, color=INK2)
    a1.set_ylabel("RSS (dB)")
    a1.set_title("AFAR flight 301-2: received samples (dots) and true breaks (shaded, $\\geq$ 4 s)", loc="left", color=INK)
    col = {STABLE: "#2a9d3c", DEGRADING: "#f2a600", RECOVERING: "#ee7fac", BROKEN: "#d6342f"}
    for k, (name, log) in enumerate(logs.items()):
        lt = log.t.values - t0
        for i in range(len(lt) - 1):
            if win[0] <= lt[i] <= win[1]:
                a2.barh(k, lt[i + 1] - lt[i], left=lt[i], height=0.6, color=col[log.state.iloc[i]], lw=0)
    a2.set_yticks(list(range(len(logs))), list(logs))
    a2.grid(False)
    a2.set_xlabel("Time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in col.values()]
    a2.legend(handles, list(col), ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.55), fontsize=6.5)
    a2.set_xlim(*win)
    fig.savefig(f"{OUT}/fig_trace.pdf", dpi=300)


def fig_terrain():
    import rasterio
    from sim.channel import knife_edge_loss
    with rasterio.open("data/dem/chimyon_srtm30.tif") as src:
        z = src.read(1).astype(float)
        tr = src.transform
    z[z < -100] = np.nan
    ny, nx = z.shape
    dx = 30.9 * np.cos(np.radians(41.55))   # m per arc-second in longitude
    dy = 30.9
    # 3 km x 3 km tile used in the simulator (centre of the raster)
    cy, cx = ny // 2, nx // 2
    hw = int(1500 / dy)
    tile = z[cy - hw:cy + hw, cx - int(1500 / dx):cx + int(1500 / dx)]
    ext = [0, tile.shape[1] * dx, 0, tile.shape[0] * dy]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ls = LightSource(azdeg=315, altdeg=45)
    a1.imshow(ls.shade(np.nan_to_num(tile, nan=np.nanmean(tile)), cmap=plt.cm.gist_earth, blend_mode="soft",
                       vert_exag=1.5, dx=dx, dy=dy), extent=ext, origin="upper")
    # search a pair of points ~1.2 km apart whose LoS at 80 m AGL is blocked
    rng = np.random.default_rng(3)
    best = None
    H = 80.0
    for _ in range(4000):
        p = rng.uniform([200, 200], [ext[1] - 200, ext[3] - 200])
        ang = rng.uniform(0, 2 * np.pi)
        q = p + 1200 * np.array([np.cos(ang), np.sin(ang)])
        if not (100 < q[0] < ext[1] - 100 and 100 < q[1] < ext[3] - 100):
            continue
        s = np.linspace(0, 1, 200)
        xs, ys = p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])
        prof = tile[(tile.shape[0] - 1 - (ys / dy)).astype(int), (xs / dx).astype(int)]
        ha, hb = prof[0] + H, prof[-1] + H
        los = ha + s * (hb - ha)
        clear = los - prof
        if np.isnan(clear).any():
            continue
        i = np.argmin(clear[5:-5]) + 5
        if clear[i] < -20 and (best is None or clear[i] > best[0]):
            best = (clear[i], p, q, s, prof, los, i)
    _, p, q, s, prof, los, i = best
    a1.plot([p[0], q[0]], [p[1], q[1]], color="white", lw=1.6)
    a1.plot([p[0], q[0]], [p[1], q[1]], "o", color=ORANGE, mec="white", ms=5)
    a1.set_xlabel("x (m)"); a1.set_ylabel("y (m)"); a1.grid(False)
    a1.set_title("(a) SRTM tile, Chimgan–Charvak (3 km)", loc="left", color=INK)
    dist = s * 1200
    a2.fill_between(dist, prof.min() - 50, prof, color="#c9b8a0", lw=0)
    a2.plot(dist, prof, color="#7a6650", lw=1)
    a2.plot(dist, los, color=ORANGE, lw=1.4, label="Line of sight (UAVs at 80 m AGL)")
    a2.plot([0, 1200], [los[0], los[-1]], "o", color=ORANGE, mec="white", ms=5)
    lam = 3e8 / 2.4e9
    d1, d2 = dist[i], 1200 - dist[i]
    h = prof[i] - los[i]
    nu = h * np.sqrt(2 * (d1 + d2) / (lam * d1 * d2))
    J = float(np.atleast_1d(knife_edge_loss(np.array([nu])))[0])
    a2.annotate(f"dominant edge: h = {h:.0f} m, $\\nu$ = {nu:.1f}\nknife-edge loss J($\\nu$) = {J:.0f} dB",
                (dist[i], prof[i]), xytext=(60, 4), textcoords="offset points", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    a2.set_ylim(prof.min() - 50, max(los.max(), prof.max()) + 60)
    a2.set_xlabel("Distance along link (m)"); a2.set_ylabel("Elevation (m a.s.l.)")
    a2.legend(loc="lower right", fontsize=6.5)
    a2.set_title("(b) Profile of the marked link", loc="left", color=INK)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{OUT}/fig_terrain.pdf", dpi=300)


if __name__ == "__main__":
    runs = pd.read_csv("results/stage8_runs.csv")
    ns = pd.read_csv("results/ns3_runs.csv")
    fig_pareto(runs, ns); fig_heatmap(runs, ns)
    if os.path.exists("data/dem/chimyon_srtm30.tif"):   # terrain and trace figures need the DEM / AFAR data
        fig_terrain(); fig_trace()
    print("figures written to", OUT)
