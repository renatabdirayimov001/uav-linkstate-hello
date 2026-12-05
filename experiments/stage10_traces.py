"""Stage 10 (revision): re-evaluation of the estimators on the held-out AFAR flights with
explicit break-onset accounting.

For every true break (invalid run >= 4 s) the outcome is one of
    already_down : the estimator already declared the link down at break onset
                   (a down interval that started in a preceding short fade and lasted
                   into the break);
    detected     : a down interval starts during the break -> delay = start - onset;
    missed       : no down interval overlaps the break.
Reported: shares of the three outcomes, the delay of breaks detected after onset, a
censored delay (already_down = 0, missed = break duration), false alarms per minute and
time wrongly declared down. Confidence intervals: cluster bootstrap over flights.
Pairwise tests: Wilcoxon on per-flight values.

Usage: python experiments/stage10_traces.py   ->  results/stage10_traces.csv,
       results/stage10_traces_breaks.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_real_traces as S  # noqa: E402
from estimator.link_state import (FourStateEstimator, Rfc3626HysteresisEstimator,  # noqa: E402
                                  TimeoutEstimator)

B = 2000


def methods(th, r, prm):
    return {
        "Timeout k=2": lambda: TimeoutEstimator(2, 1.0),
        "Timeout k=3": lambda: TimeoutEstimator(3, 1.0),
        "Timeout k=5": lambda: TimeoutEstimator(5, 1.0),
        "RFC 3626 hysteresis": lambda: Rfc3626HysteresisEstimator(t_fixed=1.0),
        "Proposed, T=1 s": lambda: FourStateEstimator(th, r, t_fixed=1.0, **prm),
        "Proposed, adaptive": lambda: FourStateEstimator(th, r, adaptive=True, **prm),
    }


def flight_rows(g, make, break_s=S.BREAK_S):
    t = g.time.values
    ep = S.runs(~g.valid.values, t)
    breaks = [(a, b) for a, b in ep if b - a >= break_s]
    up = [(a, b) for a, b in S.runs(g.valid.values, t) if b - a >= 1.0]
    log = S.run_flight(g, make())
    downs = S.down_intervals(log)
    rows = []
    for ts, te in breaks:
        ov = [(a, b) for a, b in downs if a <= te and b >= ts]
        if not ov:
            rows.append(("missed", np.nan, te - ts))
        elif ov[0][0] < ts:
            rows.append(("already_down", 0.0, 0.0))
        else:
            rows.append(("detected", ov[0][0] - ts, ov[0][0] - ts))
    fa = sum(1 for a, b in downs if not any(a <= te and b >= ts for ts, te in breaks))
    wrong = sum(max(0.0, min(b, ue) - max(a, us)) for a, b in downs for us, ue in up)
    dur = t[-1] - t[0]
    return rows, dict(fa_per_min=60 * fa / dur, wrong_pct=100 * wrong / dur,
                      hellos_per_s=len(log) / dur)


def summarise(br, fl):
    d = br[br.outcome == "detected"].delay
    return dict(breaks=len(br),
                already_down_pct=100 * (br.outcome == "already_down").mean(),
                detected_after_onset_pct=100 * (br.outcome == "detected").mean(),
                missed_pct=100 * (br.outcome == "missed").mean(),
                delay_after_onset_s=d.mean(), delay_censored_s=br.censored.mean(),
                fa_per_min=fl.fa_per_min.mean(), wrong_pct=fl.wrong_pct.mean(),
                hellos_per_s=fl.hellos_per_s.mean())


def cluster_ci(br, fl, key, rng):
    ids = fl.flight.unique()
    vals = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids))
        b = pd.concat([br[br.flight == f] for f in pick])
        f_ = pd.concat([fl[fl.flight == f] for f in pick])
        vals.append(summarise(b, f_)[key])
    return np.nanpercentile(vals, [2.5, 97.5])


def main(break_s=S.BREAK_S, tag=""):
    cfg = json.load(open(S.PARAMS))
    th, r, prm = cfg["rss_th"], cfg["r_eff"], cfg["proposed"]
    data = pd.read_csv("data/processed/afar.csv")
    brs, fls = [], []
    for (team, loc), g in data.groupby(["team", "loc"]):
        if team not in S.TEST_TEAMS:
            continue
        g = S.eval_window(g)
        for name, make in methods(th, r, prm).items():
            rows, f = flight_rows(g, make, break_s)
            fid = f"{team}-{loc}"
            brs += [dict(method=name, flight=fid, outcome=o, delay=d, censored=c) for o, d, c in rows]
            fls.append(dict(method=name, flight=fid, **f))
    br, fl = pd.DataFrame(brs), pd.DataFrame(fls)
    rng = np.random.default_rng(1)
    out = []
    for m in br.method.unique():
        s = summarise(br[br.method == m], fl[fl.method == m])
        for k in ("delay_censored_s", "fa_per_min", "wrong_pct"):
            lo, hi = cluster_ci(br[br.method == m], fl[fl.method == m], k, rng)
            s[k + "_ci"] = f"[{lo:.2f}, {hi:.2f}]"
        out.append(dict(method=m, **s))
    res = pd.DataFrame(out).set_index("method")
    pd.set_option("display.width", 250)
    print(f"break >= {break_s} s, held-out flights {S.TEST_TEAMS}")
    print(res.round(2).to_string())
    ref = fl[fl.method == "Timeout k=3"].set_index("flight")
    for m in ("Proposed, T=1 s", "Proposed, adaptive", "RFC 3626 hysteresis", "Timeout k=2"):
        x = fl[fl.method == m].set_index("flight").loc[ref.index]
        p = wilcoxon(x.fa_per_min, ref.fa_per_min).pvalue
        print(f"FA/min {m} vs k=3: {x.fa_per_min.mean():.2f} vs {ref.fa_per_min.mean():.2f}, "
              f"lower in {(x.fa_per_min < ref.fa_per_min).sum()}/{len(x)} flights, p={p:.3g}")
    res.to_csv(f"results/stage10_traces{tag}.csv")
    br.to_csv(f"results/stage10_traces_breaks{tag}.csv", index=False)


if __name__ == "__main__":
    # optional: break thresholds for the sensitivity check, e.g. 3 6
    main()
    for bs in map(float, sys.argv[1:]):
        main(bs, tag=f"_break{bs:g}s")
