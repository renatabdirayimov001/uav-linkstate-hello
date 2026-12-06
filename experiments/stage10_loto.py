"""Stage 10: leave-one-team-out cross-validation of the estimator on AFAR.

For each of the five teams, the estimator parameters (same 216-point grid as stage 3)
and the RSSI threshold are selected on the flights of the other four teams and the
estimator is evaluated on the held-out team. Selection rule (stage 3, with the corrected
delay of stage 10): minimise false alarms per minute subject to a detection rate
>= 0.97, a censored detection delay no larger than that of the k = 3 timeout on the same
training flights, and wrongly-down time <= 1 % (if no configuration is feasible, the
wrongly-down limit is dropped). Results are pooled over the 14 held-out flights.

Usage: python experiments/stage10_loto.py  -> results/stage10_loto.csv (per flight)
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_real_traces as S  # noqa: E402
from stage3_tune import GRID  # noqa: E402
from stage10_traces import flight_rows  # noqa: E402
from estimator.link_state import (TimeoutSoftEstimator, FourStateEstimator, Rfc3626HysteresisEstimator,  # noqa: E402
                                  TimeoutEstimator)


def summary(rows_list, fl_list):
    br = [r for rows in rows_list for r in rows]
    det = np.mean([o != "missed" for o, _, _ in br]) if br else np.nan
    cens = np.mean([c for _, _, c in br]) if br else np.nan
    dur_w = np.array([f["dur"] for f in fl_list])
    fa = np.sum([f["fa_per_min"] * f["dur"] for f in fl_list]) / dur_w.sum()
    wrong = np.sum([f["wrong_pct"] * f["dur"] for f in fl_list]) / dur_w.sum()
    return dict(det=det, cens=cens, fa=fa, wrong=wrong)


def evaluate(g, make):
    rows, f = flight_rows(g, make)
    t = g.time.values
    f["dur"] = t[-1] - t[0]
    return rows, f


def main():
    data = pd.read_csv("data/processed/afar.csv")
    teams = sorted(data.team.unique())
    flights = {(tm, loc): S.eval_window(g) for (tm, loc), g in data.groupby(["team", "loc"])}
    keys = list(GRID)
    configs = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())
               if v[keys.index("k_deg")] <= v[keys.index("k_mid")] <= v[keys.index("k_stable")]]
    out = []
    for held in teams:
        train = [k for k in flights if k[0] != held]
        test = [k for k in flights if k[0] == held]
        th, r = S.calibrate(data[data.team != held])
        ref = summary(*zip(*[evaluate(flights[k], lambda: TimeoutEstimator(3, 1.0)) for k in train]))
        best, best_any, best_eq = None, None, None
        for prm in configs:
            mk = lambda prm=prm: FourStateEstimator(th, r, t_fixed=1.0, **prm)  # noqa: E731
            s = summary(*zip(*[evaluate(flights[k], mk) for k in train]))
            base_ok = s["det"] >= 0.97 and s["cens"] <= ref["cens"]
            if base_ok and (best_any is None or s["fa"] < best_any[1]["fa"]):
                best_any = (prm, s)
            if base_ok and s["wrong"] <= 1.0 and (best is None or s["fa"] < best[1]["fa"]):
                best = (prm, s)
            # wrongly-down matched: no more recovered time marked down than the k = 3 timeout
            if base_ok and s["wrong"] <= ref["wrong"] and (best_eq is None or s["fa"] < best_eq[1]["fa"]):
                best_eq = (prm, s)
        sel = best or best_any or (configs[0], None)
        prm = sel[0]
        print(f"held-out team {held}: selected {prm} (wrongly-down limit "
              f"{'met' if best else 'dropped'})", flush=True)
        print(f"   wrongly-down matched selection (no more wrongly-down time than k = 3): "
              f"{'feasible: ' + str(best_eq[0]) if best_eq else 'infeasible'}", flush=True)
        meths = {
            "Timeout k=2": lambda: TimeoutEstimator(2, 1.0),
            "Timeout k=3": lambda: TimeoutEstimator(3, 1.0),
            "Timeout k=4": lambda: TimeoutEstimator(4, 1.0),
            "Timeout k=5": lambda: TimeoutEstimator(5, 1.0),
            "RFC 3626 hysteresis": lambda: Rfc3626HysteresisEstimator(t_fixed=1.0),
            "Proposed, T=1 s": lambda: FourStateEstimator(th, r, t_fixed=1.0, **prm),
            "Proposed, adaptive": lambda: FourStateEstimator(th, r, adaptive=True, **prm),
            "Four-state, miss-count (k=4)": lambda: TimeoutSoftEstimator(4, 1.0),
        }
        for k in test:
            for name, mk in meths.items():
                rows, f = evaluate(flights[k], mk)
                n = len(rows)
                out.append(dict(held_team=held, flight=f"{k[0]}-{k[1]}", method=name, breaks=n,
                                detected=sum(o != "missed" for o, _, _ in rows),
                                already=sum(o == "already_down" for o, _, _ in rows),
                                cens_sum=sum(c for _, _, c in rows),
                                after_sum=sum(d for o, d, _ in rows if o == "detected"),
                                after_n=sum(o == "detected" for o, _, _ in rows),
                                fa_per_min=f["fa_per_min"], wrong_pct=f["wrong_pct"],
                                dur=f["dur"], **{f"p_{a}": b for a, b in prm.items()}))
    df = pd.DataFrame(out)
    df.to_csv("results/stage10_loto.csv", index=False)
    pd.set_option("display.width", 200)
    agg = df.groupby("method").apply(lambda x: pd.Series(dict(
        flights=len(x), breaks=x.breaks.sum(), det_pct=100 * x.detected.sum() / x.breaks.sum(),
        already_pct=100 * x.already.sum() / x.breaks.sum(),
        delay_cens=x.cens_sum.sum() / x.breaks.sum(),
        delay_after_onset=x.after_sum.sum() / max(x.after_n.sum(), 1),
        fa_per_min=(x.fa_per_min * x.dur).sum() / x.dur.sum(),
        wrong_pct=(x.wrong_pct * x.dur).sum() / x.dur.sum())))
    print(agg.round(3).to_string())
    ref = df[df.method == "Timeout k=3"].set_index("flight")
    for m in ("Proposed, T=1 s", "Four-state, miss-count (k=4)", "Proposed, adaptive",
              "RFC 3626 hysteresis", "Timeout k=2"):
        x = df[df.method == m].set_index("flight").loc[ref.index]
        print(f"{m} vs k=3: FA lower in {(x.fa_per_min < ref.fa_per_min).sum()}/{len(x)} flights, "
              f"p = {wilcoxon(x.fa_per_min, ref.fa_per_min).pvalue:.3g}; "
              f"mean FA ratio {x.fa_per_min.sum() / ref.fa_per_min.sum():.3f}; wrongly down "
              f"lower in {(x.wrong_pct < ref.wrong_pct).sum()}/{len(x)}")


if __name__ == "__main__":
    main()
