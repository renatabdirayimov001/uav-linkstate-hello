"""Generate the data figures of the paper (run from the repository root).

    python paper/figures/make_figures.py

Inputs: results/stage7_runs.csv, data/processed/afar.csv, results/stage3_best_params.json,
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


def fig_pareto(d):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=False)
    OFFS = {"flat": {"EE-Hello": (5, -3), "OLSR 2 s": (5, -3), "OLSR-SLD": (-5, -3), "LET-CDF": (-5, -3),
                     "Fixed 1 s": (5, -10), "SFA-OLSR style": (5, 0), "ABNT style": (-5, -3)},
            "mountain": {"EE-Hello": (5, -11), "OLSR 2 s": (5, 4), "OLSR-SLD": (-5, -9), "LET-CDF": (5, -3),
                         "Fixed 1 s": (5, -3), "SFA-OLSR style": (-5, 4), "ABNT style": (-5, 4)}}
    for ax, terr, title in zip(axes, ["flat", "mountain"], ["(a) Flat terrain", "(b) Mountain terrain (SRTM)"]):
        offs = OFFS[terr]
        g = d[d.terrain == terr].groupby("method")
        m = g.agg(pdr=("pdr", "mean"), h=("hello_Bps_per_node", "mean"), e=("pdr", ci95))
        for meth, r in m.iterrows():
            s = SHORT[meth]
            prop = meth.startswith("Proposed")
            mk = {"Proposed, T = 1 s": "o", "Proposed, adaptive": "s", "Proposed, terrain-aware": "D"}.get(s, "o")
            ax.errorbar(r.h, 100 * r.pdr, yerr=100 * r.e, fmt=mk, ms=6 if prop else 4.5,
                        color=BLUE if prop else GRAY, mec="white", mew=0.8, elinewidth=1,
                        capsize=0, zorder=3 if prop else 2, label=s if prop else None)
            if not prop:
                dx, dy = offs[s]
                ax.annotate(s, (r.h, 100 * r.pdr), xytext=(dx, dy), textcoords="offset points",
                            fontsize=6.5, color=INK2, ha="left" if dx > 0 else "right")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("HELLO overhead (bytes/s per node)")
        ax.set_ylabel("Packet delivery ratio (%)")
    axes[0].legend(loc="lower right", fontsize=6.5, handletextpad=0.3)
    fig.tight_layout(w_pad=2)
    fig.savefig(f"{OUT}/fig_pareto.pdf")


def fig_heatmap(d):
    P = d.pivot_table(index=["terrain", "n_uav", "speed", "seed"], columns="method", values="pdr")
    cmap = LinearSegmentedColormap.from_list("div", ["#d6342f", "#efefef", "#1b64be"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, meth, title in zip(axes, ["Proposed (fixed T = 1 s)", "Proposed (adaptive T)"],
                               ["(a) Proposed, T = 1 s", "(b) Proposed, adaptive T"]):
        diff = (100 * (P[meth] - P["Fixed HELLO 1 s"])).groupby(level=[0, 1, 2]).mean().unstack(2)
        diff = diff.reindex(["flat", "mountain"], level=0)
        im = ax.imshow(diff.values, cmap=cmap, vmin=-2.5, vmax=2.5, aspect="auto")
        for (i, j), v in np.ndenumerate(diff.values):
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 1.6 else INK)
        ax.set_xticks(range(3), [f"{int(c)} m/s" for c in diff.columns])
        ax.set_yticks(range(len(diff)), [f"{'Flat' if t == 'flat' else 'Mountain'}, N = {n}" for t, n in diff.index]
                      if ax is axes[0] else [])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(2.5, color="white", lw=2)
        ax.set_title(title + " vs Fixed 1 s", loc="left", color=INK)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Mean $\\Delta$PDR (percentage points)")
    cb.outline.set_visible(False)
    fig.savefig(f"{OUT}/fig_heatmap.pdf")


def fig_trace():
    from estimator.link_state import FourStateEstimator, TimeoutEstimator, BROKEN, DEGRADING, RECOVERING, STABLE
    from experiments.stage3_real_traces import eval_window, run_flight
    cfg = json.load(open("results/stage3_best_params.json"))
    data = pd.read_csv("data/processed/afar.csv")
    g = eval_window(data[(data.team == 301) & (data["loc"] == 2)])
    t0 = g.time.iloc[0]
    logs = {"Timeout (k = 3)": run_flight(g, TimeoutEstimator(k=3, t_fixed=1.0)),
            "Proposed, T = 1 s": run_flight(g, FourStateEstimator(cfg["rss_th"], cfg["r_eff"], t_fixed=1.0, **cfg["proposed"]))}
    win = (95, 300)
    sel = (g.time - t0 >= win[0]) & (g.time - t0 <= win[1])
    gg = g[sel]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 3.1), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.2, 1.2], hspace=0.12))
    tt = gg.time - t0
    a1.plot(tt[gg.valid], gg.p_dbm[gg.valid], ".", ms=1.2, color=BLUE, alpha=0.5, rasterized=True)
    from experiments.stage3_real_traces import runs as _runs
    for a, b in _runs(~g.valid.values, g.time.values):
        if b - a >= 4.0 and win[0] <= a - t0 <= win[1]:
            a1.axvspan(a - t0, min(b - t0, win[1]), color="#d6342f", alpha=0.13, lw=0)
    a1.axhline(cfg["rss_th"], color=INK2, lw=0.8, ls="--")
    a1.text(win[0] + 2, cfg["rss_th"] + 1.0, "decoding threshold", fontsize=6.5, color=INK2)
    a1.set_ylabel("RSS (dB)")
    a1.set_title("Held-out AFAR flight 301-2: received samples (dots) and true breaks (shaded, $\\geq$ 4 s)", loc="left", color=INK)
    col = {STABLE: "#2a9d3c", DEGRADING: "#f2a600", RECOVERING: "#ee7fac", BROKEN: "#d6342f"}
    for k, (name, log) in enumerate(logs.items()):
        lt = log.t.values - t0
        for i in range(len(lt) - 1):
            if win[0] <= lt[i] <= win[1]:
                a2.barh(k, lt[i + 1] - lt[i], left=lt[i], height=0.6, color=col[log.state.iloc[i]], lw=0)
    a2.set_yticks([0, 1], list(logs))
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
    runs = pd.read_csv("results/stage7_runs.csv")
    fig_pareto(runs); fig_heatmap(runs); fig_terrain(); fig_trace()
    print("figures written to", OUT)
