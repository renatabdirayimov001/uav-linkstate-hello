"""Numbers quoted in the paper (run from the repository root): python paper/stats.py"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
S8, NS3 = "results/stage8_runs.csv", "results/ns3_runs.csv"
P, P1 = "Proposed (adaptive T)", "Proposed (fixed T = 1 s)"
KEY = ["n_uav", "speed", "terrain", "mobility", "n_sources", "status_rate", "seed"]
d = pd.read_csv(S8)

def paired(g, a, b, met):
    x = g[g.method == a].set_index(KEY)[met]; y = g[g.method == b].set_index(KEY)[met]
    i = x.index.intersection(y.index); diff = x[i] - y[i]
    return diff.mean(), (diff > 0).sum(), (diff < 0).sum(), wilcoxon(diff).pvalue, len(i), x[i].mean(), y[i].mean()

def show(part, a, others, mets=("pdr", "outage_%", "hello_Bps_per_node", "detect_delay_s", "false_down_%", "missed_down_%")):
    g = d[d.part == part]
    for b in others:
        out = []
        for m in mets:
            mu, w, l, p, n, xa, xb = paired(g, a, b, m)
            out.append(f"{m}: {mu:+.4f} ({w}/{l}, p={p:.1e}, rel {100*mu/xb:+.1f}%)")
        print(f"  {a} vs {b} [n={n}]\n     " + "\n     ".join(out))

print("== MAIN means"); print(d[d.part=="main"].groupby("method")[["pdr","hello_Bps_per_node","outage_%","detect_delay_s","false_down_%","missed_down_%","delay_mean_ms","delay_p95_ms"]].mean().round(3).sort_values("hello_Bps_per_node").to_string())
print("== MAIN per-terrain pdr"); print(d[d.part=="main"].pivot_table(index="method",columns="terrain",values="pdr").round(4).to_string())
print("== MAIN tests")
show("main", P1, ["Fixed HELLO 1 s", "OLSR (HELLO 2 s)", "Prediction-error (SFA-OLSR)"])
show("main", P, ["Fixed HELLO 1 s", "OLSR-SLD", "LET-CDF", "EE-Hello", "OLSR (HELLO 2 s)", "Prediction-error (SFA-OLSR)", "Fuzzy beacon (ABNT)", P1, "Proposed (terrain-aware adaptive T)"], ("pdr","outage_%","hello_Bps_per_node"))
for t in ["flat","mountain"]:
    g=d[(d.part=="main")&(d.terrain==t)]
    for b in ["Fixed HELLO 1 s"]:
        mu,w,l,p,n,_,_=paired(g,P1,b,"pdr"); print(f"  {t}: {P1} vs {b} pdr {mu:+.4f} {w}/{l} p={p:.1e}")
        mu,w,l,p,n,_,_=paired(g,P1,b,"false_down_%"); print(f"  {t}: {P1} vs {b} false_down {mu:+.4f} {w}/{l} p={p:.1e}")

# fixed-T curve
def curve(dd, key, fixed, target, met):
    out=[]
    for k, g in dd.groupby(key):
        f=g[g.method.isin(fixed)].sort_values("hello_Bps_per_node"); a=g[g.method==target]
        if len(f)<2 or a.empty: continue
        out.append((k, a[met].iloc[0]-np.interp(a.hello_Bps_per_node.iloc[0], f.hello_Bps_per_node, f[met])))
    return out
def ci(x):
    r=np.random.default_rng(0); m=[r.choice(x,len(x)).mean() for _ in range(4000)]; return np.percentile(m,[2.5,97.5])
sw=d[d.part=="sweep"]; sc=sw[["n_uav","speed","terrain"]].drop_duplicates()
mm=d[(d.part=="main")&d.method.isin([P1,P,"Fixed HELLO 1 s"])].merge(sc)
allc=pd.concat([sw,mm]); FX=[m for m in allc.method.unique() if m.startswith("Proposed (fixed T")]
print("== CURVE (Python, sweep scenarios)", sorted(FX))
print(allc.groupby("method")[["hello_Bps_per_node","pdr","outage_%"]].mean().round(3).sort_values("hello_Bps_per_node").to_string())
for tgt in [P, "Proposed (adaptive T, T_max = 2 s)", "Proposed (terrain T only)"]:
    for met in ["pdr","outage_%"]:
        r=curve(allc,["n_uav","speed","terrain","seed"],FX,tgt,met); x=np.array([v for _,v in r])
        print(f"  {tgt} {met}: {x.mean():+.4f} CI{ci(x).round(4)} better {100*np.mean(x>0 if met=='pdr' else x<0):.0f}% p={wilcoxon(x).pvalue:.1e} n={len(x)}")
r=curve(allc,["n_uav","speed","terrain","seed"],FX,P,"pdr")
cell=pd.DataFrame([dict(n_uav=k[0],speed=k[1],terrain=k[2],v=v) for k,v in r]).groupby(["terrain","n_uav","speed"]).v.mean().unstack()
print((100*cell).round(2).to_string())
for t in ["flat","mountain"]:
    x=np.array([v for k,v in r if k[2]==t]); print(f"  {t}: {x.mean():+.4f} p={wilcoxon(x).pvalue:.1e}")

# ns-3
ns=pd.read_csv(NS3); FXn=["Proposed (fixed T = 1 s)","Proposed (fixed T = 1.5 s)","Proposed (fixed T = 2 s)"]
print("== NS3 curve")
for met in ["pdr","outage_%"]:
    r=curve(ns,["terrain","n_uav","speed","seed"],FXn,P,met); x=np.array([v for _,v in r])
    print(f"  pooled {met}: {x.mean():+.4f} CI{ci(x).round(4)} p={wilcoxon(x).pvalue:.1e}")
    for sk in sorted(set(k[:3] for k,_ in r)):
        y=np.array([v for k,v in r if k[:3]==sk]); print(f"    {sk}: {y.mean():+.4f} CI{ci(y).round(4)} p={wilcoxon(y).pvalue:.1e}")
print(ns.groupby(["terrain","n_uav","speed","method"])[["pdr","hello_Bps_per_node","outage_%"]].mean().round(3).to_string())

# ablation
print("== ABLATION")
show("ablation","Abl: full (T = 1 s)",[m for m in d[d.part=="ablation"].method.unique() if "full" not in m],("pdr","outage_%","detect_delay_s","false_down_%","missed_down_%"))
print(d[d.part=="ablation"].groupby("method")[["pdr","outage_%","detect_delay_s","false_down_%","missed_down_%","route_change_%"]].mean().round(3).to_string())
# stress
print("== STRESS")
st=d[d.part=="stress"].copy()
st["cond"]=np.where(st.speed>=30,"speed 30-40",np.where(st.n_uav==50,"N=50",np.where(st.mobility!="gauss_markov",st.mobility,np.where(st.n_sources==8,"4x load","x"))))
print(st.pivot_table(index="method",columns="cond",values="pdr").round(3).to_string())
print(st.pivot_table(index="method",columns="cond",values="hello_Bps_per_node").round(1).to_string())
show("stress",P,["Fixed HELLO 1 s","OLSR-SLD",P1],("pdr","hello_Bps_per_node"))
