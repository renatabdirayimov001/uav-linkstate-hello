"""Stage 3: evaluate link-state estimators on real AERPAW AFAR traces.

Usage (from the repository root):
    .\\venv\\Scripts\\python.exe experiments\\stage3_real_traces.py

Input : data/processed/afar.csv
Output: results/stage3_metrics.csv, results/stage3_per_flight.csv,
        figures/stage3_states_example.png, figures/stage3_lead_cdf.png,
        figures/stage3_tradeoff.png

Ground truth (full-rate ~30 Hz trace):
    link break     = invalid run (quality < 70) lasting >= 4 s
    temporary fade = invalid run lasting 0.3-2 s
A HELLO is received when the trace sample nearest to its send time is valid.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from estimator.link_state import (BROKEN, DEGRADING, FourStateEstimator,  # noqa: E402
                                  LetOnlyEstimator, RssiLetEstimator,
                                  RssiThresholdEstimator, TimeoutEstimator)

BREAK_S, FADE_S, LEAD_CAP = 4.0, 0.3, 30.0
TEST_TEAMS = [301, 309, 328]   # held out: never used for tuning (see stage3_tune.py)
PARAMS = "results/stage3_best_params.json"
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def runs(mask, t):
    """Return (start, end) times of consecutive True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return [(t[a], t[b]) for a, b in zip(s, e)]


def eval_window(g, h_min=10.0):
    """Airborne part of a flight between the first and last decoded sample."""
    g = g.sort_values("time")
    air = g[g.h > h_min]
    if air.empty or not air.valid.any():
        return air
    t0, t1 = air.loc[air.valid, "time"].iloc[[0, -1]]
    return air[(air.time >= t0) & (air.time <= t1)]


def calibrate(data):
    """RSS decoding threshold and effective range from the valid samples."""
    rss_th = data.loc[data.valid, "p_dbm"].quantile(0.05)
    bins = np.arange(0, 420, 20)
    frac = data.groupby(pd.cut(data.d, bins), observed=True).valid.mean()
    below = frac[frac < 0.5]
    r_eff = below.index[0].mid if len(below) else 300.0
    return float(rss_th), float(r_eff)


def make_methods(rss_th, r_eff, t, prm=None, rssi_margin=6.0):
    prm = prm or {}
    return {
        "Timeout-k3": TimeoutEstimator(k=3, t_fixed=t),
        "Timeout-k5": TimeoutEstimator(k=5, t_fixed=t),
        "RSSI-threshold": RssiThresholdEstimator(rss_th, margin=rssi_margin, t_fixed=t),
        "LET-only": LetOnlyEstimator(r_eff, t_fixed=t),
        "RSSI+LET (OLSR+-style)": RssiLetEstimator(rss_th, r_eff, t_fixed=t),
        "Proposed (fixed T)": FourStateEstimator(rss_th, r_eff, t_fixed=t, **prm),
        "Proposed (adaptive T)": FourStateEstimator(rss_th, r_eff, adaptive=True, **prm),
    }


def run_flight(g, est):
    t_all, valid = g.time.values, g.valid.values
    rss, dist = g.p_dbm.values, g.d.values
    # radial velocity from 1 s differences of distance
    vr = np.gradient(pd.Series(dist).rolling(30, min_periods=1, center=True).mean().values, t_all)
    log, t = [], t_all[0]
    while t <= t_all[-1]:
        i = min(np.searchsorted(t_all, t), len(t_all) - 1)
        ok = bool(valid[i])
        s = est.step(t, ok, rss[i] if ok else None, dist[i], vr[i])
        log.append((t, ok, s))
        t += est.next_interval()
    return pd.DataFrame(log, columns=["t", "rx", "state"])


def down_intervals(log):
    """Intervals in which the estimator treats the link as unusable (Broken or Recovering)."""
    down = log.state.isin([BROKEN, "Recovering"]).values
    tt = log.t.values
    out, i = [], 0
    while i < len(down):
        if down[i]:
            j = i
            while j < len(down) and down[j]:
                j += 1
            out.append((tt[i], tt[j] if j < len(tt) else tt[-1]))
            i = j
        else:
            i += 1
    return out


def evaluate(log, breaks, fades, duration, up_time):
    downs = down_intervals(log)
    delays, leads, detected = [], [], 0
    for ts, te in breaks:
        ov = [(a, b) for a, b in downs if a <= te and b >= ts]
        if ov:
            detected += 1
            delays.append(max(ov[0][0] - ts, 0.0))
        # lead time: time since the last Stable -> non-Stable transition (if within LEAD_CAP)
        before = log[(log.t < ts) & (log.t >= ts - LEAD_CAP)]
        lead = 0.0
        if len(before) and before.state.iloc[-1] != "Stable":
            stable_idx = np.where(before.state.values == "Stable")[0]
            if len(stable_idx):
                lead = ts - before.t.values[stable_idx[-1] + 1]
        leads.append(lead)
    # warning precision: share of Stable -> Degrading transitions followed by a break
    st = log.state.values
    warn_t = log.t.values[1:][(st[:-1] == "Stable") & (st[1:] == DEGRADING)]
    warn_hits = sum(any(0 <= ts - w <= LEAD_CAP for ts, _ in breaks) for w in warn_t)
    false_alarms = sum(1 for a, b in downs
                       if not any(a <= te and b >= ts for ts, te in breaks))
    fade_as_break = sum(1 for fs, fe in fades
                        if any(a <= fe + 0.5 and b >= fs for a, b in downs)
                        and not any(a <= te and b >= ts for ts, te in breaks for a, b in downs
                                    if a <= fe + 0.5 and b >= fs))
    # unnecessary unavailability: declared down while the trace is valid
    t_down_wrong = 0.0
    for a, b in downs:
        t_down_wrong += sum(max(0.0, min(b, ue) - max(a, us)) for us, ue in up_time)
    return dict(breaks=len(breaks), detected=detected, delays=delays, leads=leads,
                false_alarms=false_alarms, fades=len(fades), fade_as_break=fade_as_break,
                hellos=len(log), duration=duration, down_wrong_s=t_down_wrong,
                warnings=len(warn_t), warn_hits=warn_hits,
                flaps=len(downs))


def main():
    data = pd.read_csv("data/processed/afar.csv")
    prm, margin = {}, 6.0
    if os.path.exists(PARAMS):
        with open(PARAMS) as fh:
            cfg = json.load(fh)
        rss_th, r_eff = cfg["rss_th"], cfg["r_eff"]
        prm, margin = cfg["proposed"], cfg["rssi_margin"]
        print(f"Using parameters tuned on teams {cfg['train_teams']}: {prm}")
    else:
        rss_th, r_eff = calibrate(data)
        print("No tuned parameters found (run experiments/stage3_tune.py first); using defaults")
    print(f"Calibration: RSS threshold = {rss_th:.1f} dB, effective range = {r_eff:.0f} m")

    rows, all_leads, example = [], {}, None
    for t_fixed in (0.5, 1.0):
        for (team, loc), g in data.groupby(["team", "loc"]):
            g = eval_window(g)
            t, inv = g.time.values, ~g.valid.values
            ep = runs(inv, t)
            breaks = [(a, b) for a, b in ep if b - a >= BREAK_S]
            fades = [(a, b) for a, b in ep if FADE_S <= b - a < BREAK_S]
            for name, est in make_methods(rss_th, r_eff, t_fixed, prm, margin).items():
                if name == "Proposed (adaptive T)" and t_fixed != 1.0:
                    continue
                label = name if "adaptive" in name else f"{name} @T={t_fixed}s"
                log = run_flight(g, est)
                up = [(a, b) for a, b in runs(g.valid.values, t) if b - a >= 1.0]
                r = evaluate(log, breaks, fades, t[-1] - t[0], up)
                r.update(method=label, team=team, loc=loc)
                rows.append(r)
                all_leads.setdefault(label, []).extend(r["leads"])
                if (example is None and name.startswith("Proposed (fixed") and t_fixed == 1.0
                        and team in TEST_TEAMS and len(breaks) >= 5):
                    example = (team, loc, g, log)

    per = pd.DataFrame(rows)
    agg = aggregate(per)
    test = aggregate(per[per.team.isin(TEST_TEAMS)])
    per.drop(columns=["delays", "leads"]).to_csv("results/stage3_per_flight.csv", index=False)
    agg.to_csv("results/stage3_metrics.csv")
    test.to_csv("results/stage3_metrics_test_flights.csv")
    pd.set_option("display.width", 250)
    cols = ["detection_rate", "mean_detect_delay_s", "false_alarms_per_min", "fade_as_break_%",
            "hellos_per_s", "wrongly_down_%", "warned_breaks_%", "median_lead_s", "warning_precision"]
    print("All flights:")
    print(agg[cols].to_string())
    print(f"\nHELD-OUT test flights (teams {TEST_TEAMS}), not used for tuning:")
    print(test[cols].to_string())
    plot(per, agg, all_leads, example, rss_th)


def aggregate(per):
    agg = per.groupby("method").apply(lambda d: pd.Series({
        "breaks": d.breaks.sum(),
        "detection_rate": d.detected.sum() / max(d.breaks.sum(), 1),
        "mean_detect_delay_s": np.mean(sum(d.delays, [])) if sum(d.delays, []) else np.nan,
        "p95_detect_delay_s": np.percentile(sum(d.delays, []), 95) if sum(d.delays, []) else np.nan,
        "median_lead_s": np.median([x for x in sum(d.leads, []) if x > 0]) if any(x > 0 for x in sum(d.leads, [])) else 0.0,
        "warning_precision": d.warn_hits.sum() / max(d.warnings.sum(), 1),
        "warned_breaks_%": 100 * np.mean(np.array(sum(d.leads, [])) > 0),
        "false_alarms_per_min": d.false_alarms.sum() / (d.duration.sum() / 60),
        "fade_as_break_%": 100 * d.fade_as_break.sum() / max(d.fades.sum(), 1),
        "hellos_per_s": d.hellos.sum() / d.duration.sum(),
        "wrongly_down_%": 100 * d.down_wrong_s.sum() / d.duration.sum(),
        "down_events_per_min": d.flaps.sum() / (d.duration.sum() / 60),
    }), include_groups=False).round(3)
    # break-vs-fade F1 (positive class = break)
    tp = per.groupby("method").detected.sum()
    fp = per.groupby("method").fade_as_break.sum()
    fn = per.groupby("method").breaks.sum() - tp
    prec, rec = tp / (tp + fp).clip(lower=1), tp / (tp + fn).clip(lower=1)
    agg["break_vs_fade_F1"] = (2 * prec * rec / (prec + rec).clip(lower=1e-9)).round(3)
    return agg


def plot(per, agg, all_leads, example, rss_th):
    # Figure 1: example trace with states
    if example:
        team, loc, g, log = example
        fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True, height_ratios=[3, 1])
        gv = g[g.valid]
        ax[0].plot(gv.time, gv.p_dbm, ".", ms=1, alpha=0.4, label="RSS (valid samples)")
        ax[0].axhline(rss_th, color="k", ls="--", lw=0.8, label="decoding threshold")
        for a, b in runs(~g.valid.values, g.time.values):
            if b - a >= BREAK_S:
                ax[0].axvspan(a, b, color="red", alpha=0.15)
        ax[0].set_ylabel("RSS (dB)")
        ax[0].legend(loc="upper right", fontsize=8)
        code = {"Stable": 0, "Degrading": 1, "Recovering": 2, "Broken": 3}
        ax[1].step(log.t, log.state.map(code), where="post")
        ax[1].set_yticks(list(code.values()), list(code.keys()))
        ax[1].set_xlabel("Time (s)")
        ax[0].set_title(f"AFAR flight {team}/loc{loc}: proposed estimator (red = ground-truth breaks)")
        plt.tight_layout()
        plt.savefig("figures/stage3_states_example.png", dpi=200)

    # Figure 2: lead-time CDF (T = 1 s)
    plt.figure(figsize=(6, 4))
    for label, L in all_leads.items():
        if "@T=0.5" in label or label.startswith("Timeout"):
            continue
        x = np.sort(L)
        plt.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=label)
    plt.xlabel("Warning lead time before break (s)")
    plt.ylabel("CDF")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/stage3_lead_cdf.png", dpi=200)

    # Figure 3: false alarms vs detection delay (T = 1 s and adaptive), marker size = HELLO rate
    plt.figure(figsize=(6.5, 4.2))
    sel = agg[[("@T=1.0s" in m) or ("adaptive" in m) for m in agg.index]]
    sel = sel.drop([m for m in sel.index if m.startswith(("LET-only", "RSSI+LET"))], errors="ignore")
    for m, r in sel.iterrows():
        plt.scatter(r.mean_detect_delay_s, r.false_alarms_per_min, s=120 * r.hellos_per_s,
                    label=f"{m.replace(' @T=1.0s', '')} ({r.hellos_per_s:.2f} HELLO/s)")
    plt.xlabel("Mean break-detection delay (s)")
    plt.ylabel("False break alarms per minute")
    plt.title("Lower-left is better (T = 1 s unless adaptive)")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/stage3_tradeoff.png", dpi=200)
    print("Saved results/stage3_*.csv and figures/stage3_*.png")


if __name__ == "__main__":
    main()
