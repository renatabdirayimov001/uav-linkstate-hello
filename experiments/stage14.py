"""Stage 14: checks requested before submission (parallel, resumable).

Usage (repository root, WSL, venv active):
    python experiments/stage14.py --quick     # smoke test
    python experiments/stage14.py             # everything (~2 h with 7 workers)

Parts (finished runs are appended to results/stage14_runs.csv and skipped on restart):
  tune10  re-tuning of 4S-MC (k, penalty), the 4S-XL penalty and the Kalman baseline on ten
          training seeds (100-109) instead of three          -> results/stage14_tune_runs.csv
  mcabl   ablation of 4S-MC (N = 20/30, 10/20 m/s, both terrains, 10 seeds): no Recovering
          state, delete after 2 misses, no penalty (binary k = 4), Kalman with k = 4
  robust  4S-MC and the Kalman baseline in the stress, air-to-air and group-mobility
          scenarios of stage 10 (paired with the stage-10 runs of the same seeds)
  final   main grid with the ten-seed selections (4S-MC k = 4, penalty 3; 4S-XL penalty 2)
  nlb     4S-XL with the non-linearised lifetime bound on the 120 scenarios with 10/20 m/s:
          adaptive interval (local and requested) and the fixed-interval curve (early degrade)
"""
import argparse
import itertools
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage10 as s10  # noqa: E402  (sets the working directory to the repository root)

RUNS = "results/stage14_runs.csv"
TUNE_RUNS = "results/stage14_tune_runs.csv"
KEY = s10.KEY
TUNE_KEY = KEY + ["config"]
TRAIN10 = list(range(100, 110))


def methods():
    from estimator.link_state import TimeoutSoftEstimator, KalmanThreeStageEstimator
    from sim_methods import proposed_params, proposed_v2, stage12_baseline, timeout
    prm = proposed_params()
    m = {}
    # 4S-MC ablation (tuned 4S-MC: k = 4, penalty 2)
    m["MC: full"] = stage12_baseline("Timeout + soft penalties", k=4, penalty=2.0)
    m["MC: no Recovering state"] = dict(
        factory=lambda th, r: TimeoutSoftEstimator(k=4, t_fixed=1.0, m_recover=1),
        proactive=True, degrading_penalty=2.0, recovering_penalty=10.0)
    m["MC: delete after 2 misses"] = stage12_baseline("Timeout + soft penalties", k=2, penalty=2.0)
    m["MC: no penalty (binary k = 4)"] = timeout(k=4, t=1.0)
    m["MC: Kalman warning, k = 4"] = dict(
        factory=lambda th, r: KalmanThreeStageEstimator(th, k=4, t_fixed=1.0),
        proactive=True, degrading_penalty=2.0)
    # robustness
    m["4S-MC"] = m["MC: full"]
    m["Kalman three-stage"] = stage12_baseline("Kalman three-stage", k=2, penalty=3.0)
    # non-linearised bound
    nl = dict(bound_form="worst")
    m["XL-NL: adaptive (local)"] = proposed_v2(prm, adaptive=True, interval_mode="own", **nl)
    m["XL-NL: adaptive (requested)"] = proposed_v2(prm, adaptive=True, **nl)
    for T in (1.0, 1.5, 2.0, 2.5, 3.0):
        m[f"XL-NL: fixed T = {T:g} s, early degrade"] = proposed_v2(
            prm, adaptive=False, t_fixed=T, early_degrade=True, **nl)
    # selections of the ten-seed tuning (results/stage14_params.json)
    m["4S-MC (10-seed tuning: k = 4, penalty 3)"] = stage12_baseline("Timeout + soft penalties", k=4, penalty=3.0)
    m["4S-XL, T = 1 s (10-seed tuning: penalty 2)"] = proposed_v2(prm, adaptive=False, penalty=2.0)
    m["4S-XL, adaptive (10-seed tuning: penalty 2)"] = proposed_v2(prm, adaptive=True, interval_mode="own",
                                                                   penalty=2.0)
    return m


TUNE_GRID = {
    "4S-MC": [dict(k=k, penalty=p) for k in (2, 3, 4) for p in (1.2, 1.5, 2.0, 3.0)],
    "Kalman three-stage": [dict(k=k, penalty=p) for k in (2, 3) for p in (1.5, 3.0)],
    "4S-XL": [dict(penalty=p) for p in (1.2, 1.5, 2.0, 3.0)],
}


def tune_method(name, kw):
    from sim_methods import proposed_params, proposed_v2, stage12_baseline
    if name == "4S-MC":
        return stage12_baseline("Timeout + soft penalties", **kw)
    if name == "Kalman three-stage":
        return stage12_baseline("Kalman three-stage", **kw)
    return proposed_v2(proposed_params(), adaptive=False, penalty=kw["penalty"])


def one_run(job):
    from sim.network import Simulator
    meth = tune_method(job["method"], json.loads(job["config"])) if job["part"] == "tune10" \
        else methods()[job["method"]]
    t0 = time.time()
    r = Simulator(s10.make_cfg(job), meth, job["seed"]).run()
    r.update(job)
    r["runtime_s"] = time.time() - t0
    return r


def run_jobs(jobs, path, workers, key):
    s10.one_run = one_run
    return s10.run_jobs(jobs, path, workers, key)


def part_jobs(part, seeds):
    if part == "mcabl":
        sc = s10.grid((20, 30), (10, 20))
        meths = [m for m in methods() if m.startswith("MC:")]
        return [dict(s, part=part, seed=sd, method=m) for s, sd, m in itertools.product(sc, seeds, meths)]
    if part == "robust":
        jobs = []
        for p in ("stress", "a2a", "group"):
            for j in s10.part_jobs(p):
                if j["method"] == "Fixed HELLO 1 s" and j["seed"] in seeds:
                    for m in ("4S-MC", "Kalman three-stage"):
                        jobs.append(dict(j, method=m))
        return jobs
    if part == "nlb":
        sc = s10.grid((10, 20, 30), (10, 20))
        meths = [m for m in methods() if m.startswith("XL-NL:")]
        return [dict(s, part=part, seed=sd, method=m) for s, sd, m in itertools.product(sc, seeds, meths)]
    if part == "final":
        sc = s10.grid((10, 20, 30), (5, 10, 20))
        meths = [m for m in methods() if "10-seed tuning" in m]
        return [dict(s, part=part, seed=sd, method=m) for s, sd, m in itertools.product(sc, seeds, meths)]
    raise ValueError(part)


def do_tune(workers, seeds):
    jobs = [dict(s, part="tune10", seed=sd, method=name, config=json.dumps(kw, sort_keys=True))
            for name, g in TUNE_GRID.items() for kw in g
            for s in s10.grid((10,), (10, 20)) for sd in seeds]
    run_jobs(jobs, TUNE_RUNS, workers, TUNE_KEY)
    d = pd.read_csv(TUNE_RUNS)
    best = {}
    for name, g in d.groupby("method"):
        for label, sub in (("seeds 100-102", g[g.seed <= 102]), ("seeds 100-109", g)):
            agg = sub.groupby("config").agg(pdr=("pdr", "mean"), hello=("hello_Bps_per_node", "mean"))
            agg = agg.sort_values(["pdr", "hello"], ascending=[False, True])
            print(f"\n  {name}, {label}\n" + agg.round(4).to_string())
            best[f"{name} ({label})"] = json.loads(agg.index[0])
    json.dump(best, open("results/stage14_params.json", "w"), indent=2)
    print("\n  -> results/stage14_params.json:", best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["tune10", "mcabl", "robust", "nlb", "final", "all"], default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    args = ap.parse_args()
    global RUNS, TUNE_RUNS
    test, train = s10.TEST_SEEDS, TRAIN10
    if args.quick:
        RUNS, TUNE_RUNS = "results/stage14_runs_quick.csv", "results/stage14_tune_quick.csv"
        test, train = [0], [100]
    if not os.path.exists(s10.DEM):
        print(f"WARNING: {s10.DEM} not found - mountain runs will fail.")
    parts = ["tune10", "mcabl", "robust", "nlb", "final"] if args.part == "all" else [args.part]
    t0 = time.time()
    for p in parts:
        print(f"\n### part: {p}", flush=True)
        if p == "tune10":
            if args.quick:
                print("  (quick: skipped)")
                continue
            do_tune(args.workers, train)
            continue
        jobs = part_jobs(p, test)
        if args.quick:
            jobs = [j for j in jobs if j["terrain"] == "flat" and j["n_uav"] <= 20][:12]
        run_jobs(jobs, RUNS, args.workers, KEY)
    if os.path.exists(RUNS):
        d = pd.read_csv(RUNS)
        cols = ["pdr", "hello_Bps_per_node", "false_down_%", "missed_down_%", "detect_censored_s"]
        for part, g in d.groupby("part"):
            print(f"\n== {part} ({len(g)} runs)")
            print(g.groupby("method")[cols].mean().round(4).to_string())
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Send results/stage14_runs.csv, "
          "results/stage14_tune_runs.csv and results/stage14_params.json")


if __name__ == "__main__":
    main()
