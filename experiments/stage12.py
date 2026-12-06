"""Stage 12: fairness checks requested before submission (parallel, resumable).

Usage (from the repository root, WSL, venv active):
    python experiments/stage12.py --quick          # smoke test, a few minutes
    python experiments/stage12.py                  # everything (~1.5 h with 7 workers)

Parts, in the order they run (finished runs are appended to results/stage12_runs.csv and
skipped on restart):
  tune   baselines that get the same soft routing signal as the proposed method, a standard
         OLSRv2/NHDP metric (RFC 7779 DAT) and a three-stage Kalman hysteresis, tuned on
         training seeds 100-102 like every other baseline   -> results/stage12_params.json
  main   180-scenario grid: the four tuned baselines above and the Fixed 1 s timeout with
         k = 3 and k = 4 (per-scenario best k = oracle-tuned timeout); paired with the
         stage-10 runs of the same seeds
  pen    the proposed method with its Degrading penalty tuned on the same grid (T = 1 s and
         adaptive), so that every soft-signal method has a tuned penalty
  abl    estimator ablation with the calibrated bound (N = 20/30, 10/20 m/s, both terrains,
         10 seeds = 80 paired runs per variant)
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

RUNS = "results/stage12_runs.csv"
TUNE_RUNS = "results/stage12_tune_runs.csv"
KEY = s10.KEY
TUNE_KEY = KEY + ["config"]


def one_run(job):
    from sim.network import Simulator
    from sim_methods import stage12_baseline, stage12_methods
    if job["part"] == "tune":
        meth = stage12_baseline(job["method"], **json.loads(job["config"]))
    else:
        meth = stage12_methods()[job["method"]]
    t0 = time.time()
    r = Simulator(s10.make_cfg(job), meth, job["seed"]).run()
    r.update(job)
    r["runtime_s"] = time.time() - t0
    return r


def run_jobs(jobs, path, workers, key):
    s10.one_run = one_run                    # Pool pickles s10.one_run by name
    return s10.run_jobs(jobs, path, workers, key)


def do_tune(workers, seeds):
    from sim_methods import S12_GRID, S12_PARAMS
    jobs = []
    for name, grid_ in S12_GRID.items():
        for kw in grid_:
            for s in s10.grid((10,), (10, 20)):
                for seed in seeds:
                    jobs.append(dict(s, part="tune", seed=seed, method=name,
                                     config=json.dumps(kw, sort_keys=True)))
    run_jobs(jobs, TUNE_RUNS, workers, TUNE_KEY)
    d = pd.read_csv(TUNE_RUNS)
    best = {}
    print("\n  Tuning on training seeds (objective: highest mean PDR, ties -> lower overhead)")
    for name, g in d.groupby("method"):
        agg = g.groupby("config").agg(pdr=("pdr", "mean"), hello=("hello_Bps_per_node", "mean"),
                                      fd=("false_down_%", "mean"))
        agg = agg.sort_values(["pdr", "hello"], ascending=[False, True])
        print(f"\n  {name}\n" + agg.round(4).to_string())
        best[name] = json.loads(agg.index[0])
    json.dump(best, open(S12_PARAMS, "w"), indent=2)
    print(f"\n  -> {S12_PARAMS}: {best}")


def part_jobs(part, seeds):
    from sim_methods import S12_DEFAULTS, stage12_methods
    if part == "main":
        sc = s10.grid((10, 20, 30), (5, 10, 20))
        meths = [m for m in S12_DEFAULTS if not m.startswith("Proposed")] + \
            ["Fixed HELLO 1 s (k = 3)", "Fixed HELLO 1 s (k = 4)"]
    elif part == "pen":
        sc = s10.grid((10, 20, 30), (5, 10, 20))
        meths = ["Proposed (fixed T = 1 s), tuned penalty", "Proposed (adaptive T), tuned penalty"]
    elif part == "abl":
        sc = s10.grid((20, 30), (10, 20))
        meths = [m for m in stage12_methods() if m.startswith("Abl2:")]
    else:
        raise ValueError(part)
    return [dict(s, part=part, seed=seed, method=m)
            for s, seed, m in itertools.product(sc, seeds, meths)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["tune", "main", "abl", "pen", "all"], default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    args = ap.parse_args()
    global RUNS, TUNE_RUNS
    train, test = s10.TRAIN_SEEDS, s10.TEST_SEEDS
    if args.quick:
        RUNS, TUNE_RUNS = "results/stage12_runs_quick.csv", "results/stage12_tune_quick.csv"
        train, test = [100], [0]
    if not os.path.exists(s10.DEM):
        print(f"WARNING: {s10.DEM} not found - mountain runs will fail.")
    parts = ["tune", "main", "abl", "pen"] if args.part == "all" else [args.part]
    t0 = time.time()
    for p in parts:
        print(f"\n### part: {p}", flush=True)
        if p == "tune":
            if args.quick:
                print("  (quick: tuning skipped, defaults used)")
                continue
            do_tune(args.workers, train)
        else:
            jobs = part_jobs(p, test)
            if args.quick:
                jobs = [j for j in jobs if j["n_uav"] == min(x["n_uav"] for x in jobs)
                        and j["speed"] == 10.0 and j["terrain"] == "flat"]
            run_jobs(jobs, RUNS, args.workers, KEY)
    if os.path.exists(RUNS):
        d = pd.read_csv(RUNS)
        cols = ["pdr", "hello_Bps_per_node", "false_down_%", "missed_down_%", "detect_censored_s"]
        for part, g in d.groupby("part"):
            print(f"\n== {part} ({len(g)} runs)")
            print(g.groupby("method")[cols].mean().round(4).to_string())
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Send results/stage12_runs.csv, "
          "results/stage12_tune_runs.csv and results/stage12_params.json")


if __name__ == "__main__":
    main()
