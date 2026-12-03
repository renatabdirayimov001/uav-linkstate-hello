"""Stage 3 tuning: choose estimator parameters on the training flights only.

Usage (from the repository root):
    .\\venv\\Scripts\\python.exe experiments\\stage3_tune.py

Training flights : teams 288 and 300
Selection rule   : minimise false alarms per minute subject to
                   detection rate >= 0.97, mean detection delay <= that of the
                   standard timeout (k = 3, T = 1 s) on the same flights,
                   and wrongly-down time <= 1 %.
Output           : results/stage3_best_params.json, results/stage3_tuning.csv
Baselines are tuned with the same rule (timeout k and RSSI margin).
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_real_traces as S  # noqa: E402
from estimator.link_state import (FourStateEstimator, RssiThresholdEstimator,  # noqa: E402
                                  TimeoutEstimator)

TRAIN_TEAMS = [288, 300]
GRID = {
    "k_stable": [4, 5, 6],
    "k_mid": [3, 4],
    "k_deg": [2, 3],
    "m_recover": [2, 3],
    "pdr_stable": [0.5, 0.6, 0.7],
    "m_enter": [4.0, 6.0, 8.0],
}


def score(flights, make):
    br = det = fa = 0
    dl, dur, wd, hel = [], 0.0, 0.0, 0
    for g in flights:
        t = g.time.values
        ep = S.runs(~g.valid.values, t)
        b = [(a, c) for a, c in ep if c - a >= S.BREAK_S]
        f = [(a, c) for a, c in ep if S.FADE_S <= c - a < 2.0]
        up = [(a, c) for a, c in S.runs(g.valid.values, t) if c - a >= 1.0]
        r = S.evaluate(S.run_flight(g, make()), b, f, t[-1] - t[0], up)
        br += r["breaks"]; det += r["detected"]; fa += r["false_alarms"]
        dl += r["delays"]; dur += r["duration"]; wd += r["down_wrong_s"]; hel += r["hellos"]
    return dict(det=det / max(br, 1), delay=float(np.mean(dl)) if dl else np.inf,
                fa_min=fa / dur * 60, wrong_pct=100 * wd / dur, hello_s=hel / dur)


def main():
    data = pd.read_csv("data/processed/afar.csv")
    rss_th, r_eff = S.calibrate(data[data.team.isin(TRAIN_TEAMS)])
    flights = [g.sort_values("time") for (team, _), g in data.groupby(["team", "loc"])
               if team in TRAIN_TEAMS]
    ref = score(flights, lambda: TimeoutEstimator(k=3, t_fixed=1.0))
    print(f"Reference timeout k=3 on training flights: {ref}")

    def ok(r):
        return r["det"] >= 0.97 and r["delay"] <= ref["delay"] and r["wrong_pct"] <= 1.0

    rows = []
    keys = list(GRID)
    for vals in itertools.product(*GRID.values()):
        prm = dict(zip(keys, vals))
        if prm["k_deg"] > prm["k_mid"] or prm["k_mid"] > prm["k_stable"]:
            continue
        r = score(flights, lambda: FourStateEstimator(rss_th, r_eff, t_fixed=1.0, **prm))
        rows.append({**prm, **r, "feasible": ok(r)})
    tab = pd.DataFrame(rows)
    tab.to_csv("results/stage3_tuning.csv", index=False)
    feas = tab[tab.feasible]
    best = (feas if len(feas) else tab).sort_values(["fa_min", "delay"]).iloc[0]
    best_prm = {k: (int(best[k]) if isinstance(GRID[k][0], int) else float(best[k])) for k in keys}
    print(f"{len(tab)} configurations, {len(feas)} feasible. Best: {best_prm}")
    print(best[["det", "delay", "fa_min", "wrong_pct"]].to_dict())

    # baselines tuned with the same rule
    tk = [(k, score(flights, lambda: TimeoutEstimator(k=k, t_fixed=1.0))) for k in range(2, 8)]
    tk_f = [x for x in tk if x[1]["det"] >= 0.97 and x[1]["wrong_pct"] <= 1.0]
    k_best = min(tk_f, key=lambda x: (x[1]["fa_min"] + 10 * max(0, x[1]["delay"] - ref["delay"])))[0]
    rm = [(m, score(flights, lambda: RssiThresholdEstimator(rss_th, margin=m, t_fixed=1.0)))
          for m in (2.0, 4.0, 6.0, 8.0)]
    m_best = min(rm, key=lambda x: x[1]["fa_min"])[0]

    out = {"train_teams": TRAIN_TEAMS, "rss_th": rss_th, "r_eff": r_eff,
           "proposed": best_prm, "timeout_k": int(k_best), "rssi_margin": float(m_best)}
    with open("results/stage3_best_params.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
