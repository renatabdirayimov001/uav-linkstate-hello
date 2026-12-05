"""Break-level and flight-level statistics for the AFAR evaluation (held-out teams).
Run from the repository root: python paper/afar_stats.py"""
import json, sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "experiments")
from stage3_real_traces import eval_window, run_flight, down_intervals, runs, BREAK_S, TEST_TEAMS
from estimator.link_state import FourStateEstimator, TimeoutEstimator

cfg = json.load(open("results/stage3_best_params.json"))
data = pd.read_csv("data/processed/afar.csv")
M = {"k3": lambda: TimeoutEstimator(k=3, t_fixed=1.0), "k5": lambda: TimeoutEstimator(k=5, t_fixed=1.0),
     "prop": lambda: FourStateEstimator(cfg["rss_th"], cfg["r_eff"], t_fixed=1.0, **cfg["proposed"]),
     "adapt": lambda: FourStateEstimator(cfg["rss_th"], cfg["r_eff"], adaptive=True, **cfg["proposed"])}
rows, fl = [], []
for (team, loc), g in data[data.team.isin(TEST_TEAMS)].groupby(["team", "loc"]):
    g = eval_window(g)
    if g.empty: continue
    br = [(a, b) for a, b in runs(~g.valid.values, g.time.values) if b - a >= BREAK_S]
    dur = g.time.iloc[-1] - g.time.iloc[0]
    for name, f in M.items():
        downs = down_intervals(run_flight(g, f()))
        for bi, (ts, te) in enumerate(br):
            ov = [(a, b) for a, b in downs if a <= te and b >= ts]
            rows.append(dict(flight=f"{team}-{loc}", b=bi, m=name, det=bool(ov), delay=max(ov[0][0] - ts, 0) if ov else np.nan))
        fa = sum(1 for a, b in downs if not any(a <= te and b >= ts for ts, te in br))
        fl.append(dict(flight=f"{team}-{loc}", m=name, fa=fa, dur=dur))
r = pd.DataFrame(rows); f = pd.DataFrame(fl)
P = r.pivot_table(index=["flight", "b"], columns="m", values="delay")
print("breaks:", len(P))
for a, b in [("prop", "k3"), ("adapt", "k3"), ("prop", "k5")]:
    x = (P[a] - P[b]).dropna()
    rng = np.random.default_rng(0)
    bs = [1 - P[a].iloc[i].mean() / P[b].iloc[i].mean() for i in [rng.integers(0, len(P), len(P)) for _ in range(5000)]]
    print(f"delay {a}-{b}: n={len(x)} mean {x.mean():+.3f}s ({P[a].mean():.3f} vs {P[b].mean():.3f}), "
          f"rel reduction {1-P[a].mean()/P[b].mean():.3f} CI {np.nanpercentile(bs,[2.5,97.5]).round(3)}, "
          f"lower {int((x<0).sum())} higher {int((x>0).sum())}, p={wilcoxon(x).pvalue:.1e}")
F = f.pivot_table(index="flight", columns="m", values="fa"); D = f.groupby("flight").dur.first()
for a, b in [("prop", "k3"), ("adapt", "k3")]:
    rng = np.random.default_rng(0); idx = F.index.values
    bs = []
    for _ in range(5000):
        s = rng.choice(idx, len(idx)); bs.append(1 - F.loc[s, a].sum() / F.loc[s, b].sum())
    rate = (F[a] - F[b]) / D * 60
    print(f"false alarms {a} vs {b}: {F[a].sum()/D.sum()*60:.2f} vs {F[b].sum()/D.sum()*60:.2f} per min, "
          f"reduction {1-F[a].sum()/F[b].sum():.3f} CI {np.percentile(bs,[2.5,97.5]).round(3)}, "
          f"lower in {int((rate<0).sum())}/{len(rate)} flights, p={wilcoxon(rate).pvalue:.4f}")
