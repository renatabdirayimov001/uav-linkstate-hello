"""Exploratory check: first-order vs non-linearised LET bound (flat, N = 10/20, 10/20 m/s, seeds 0-4)."""
import sys, os, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import stage10 as s10
from multiprocessing import Pool
import pandas as pd
from sim_methods import proposed_v2, proposed_params, stage12_baseline, timeout
def meths():
    prm=proposed_params()
    return {"XL linear": proposed_v2(prm, adaptive=False),
            "XL worst": proposed_v2(prm, adaptive=False, bound_form="worst"),
            "XL worst adaptive": proposed_v2(prm, adaptive=True, bound_form="worst"),
            "MC": stage12_baseline("Timeout + soft penalties", k=4, penalty=2.0),
            "Fixed": timeout(k=2, t=1.0)}
def run(job):
    from sim.network import Simulator
    r=Simulator(s10.make_cfg(job), meths()[job["method"]], job["seed"]).run(); r.update(job); return r
if __name__=="__main__":
    jobs=[dict(s, seed=sd, method=m) for s in s10.grid((10,20),(10,20)) if s["terrain"]=="flat" for sd in range(5) for m in meths()]
    with Pool(2) as p: rs=p.map(run, jobs)
    d=pd.DataFrame(rs); d.to_csv('results/stage13_bound_check.csv',index=False)
    print(d.groupby('method')[['pdr','hello_Bps_per_node','false_down_%','missed_down_%','detect_censored_s']].mean().round(4))
