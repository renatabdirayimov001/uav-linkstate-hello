"""Stage 8: fair baseline tuning, ablation, fixed-interval sweep and stress scenarios (parallel, resumable).

Usage (from the repository root, Windows PowerShell):
    .\\venv\\Scripts\\python.exe experiments\\stage8.py --quick      # smoke test, ~5 min
    .\\venv\\Scripts\\python.exe experiments\\stage8.py              # everything, in order

Parts (run in this order; --part runs a single one):
  tune      fair tuning of every baseline on the training seeds (100-102), same budget and
            scenarios as the proposed estimator -> results/baseline_params.json
  main      full 180-scenario grid again, all methods, baselines with tuned parameters
            (adds the early-warning and route-change metrics)
  ablation  contribution of each part of the estimator (N = 20, 10/20 m/s, both terrains)
  sweep     proposed estimator with fixed T = 1.5 ... 3 s, T_max = 2 s and the corrected
            terrain-aware variant (t_blk shortens only the interval)
  stress    harder conditions: 30/40 m/s, N = 50, random-waypoint and zigzag search
            mobility, 4x traffic load

Every finished run is appended to results/stage8_runs.csv, so the script can be stopped
and restarted; finished runs are skipped.
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

DEM = "data/dem/chimyon_srtm30.tif"
RUNS = "results/stage8_runs.csv"
TUNE_RUNS = "results/stage8_tune_runs.csv"
BASE_PARAMS = "results/baseline_params.json"
TRAIN_SEEDS = [100, 101, 102]
TEST_SEEDS = list(range(10))
KEY = ["part", "n_uav", "speed", "terrain", "mobility", "n_sources", "status_rate", "seed", "method"]

CORE = ["Fixed HELLO 1 s", "OLSR-SLD", "LET-CDF", "Prediction-error (SFA-OLSR)",
        "Fuzzy beacon (ABNT)", "Proposed (fixed T = 1 s)", "Proposed (adaptive T)"]


def scen(n, v, terr, mob="gauss_markov", src=4, rate=1.0):
    return dict(n_uav=n, speed=float(v), terrain=terr, mobility=mob, n_sources=src, status_rate=rate)


# ---------------------------------------------------------------- tuning grid
def tune_grid():
    from baselines.hello_schemes import SCHEMES
    g = {}
    for name in ["Fixed HELLO 1 s", "OLSR (HELLO 2 s)"]:
        g[name] = [dict(k=k) for k in (2, 3, 4)]
    for name in SCHEMES:
        g[name] = [dict(k=k, t_scale=s) for k in (2, 3, 4) for s in (0.75, 1.0, 1.5)]
    return g


def tune_scenarios():
    return [scen(10, v, t) for v in (10, 20) for t in ("flat", "mountain")]


def method_from(name, kw):
    from sim_methods import all_methods
    return all_methods(base={name: kw})[name]


# ---------------------------------------------------------------- experiment parts
def part_jobs(part):
    from sim_methods import all_methods, stage8_variants
    jobs = []
    if part == "main":
        sc = [scen(n, v, t) for t in ("flat", "mountain") for n in (10, 20, 30) for v in (5, 10, 20)]
        meths = list(all_methods())
    elif part == "ablation":
        sc = [scen(20, v, t) for t in ("flat", "mountain") for v in (10, 20)]
        meths = [m for m in stage8_variants() if m.startswith("Abl:")]
    elif part == "sweep":
        sc = [scen(n, v, t) for t in ("flat", "mountain") for n in (10, 20, 30) for v in (10, 20)]
        meths = [m for m in stage8_variants() if not m.startswith("Abl:")]
    elif part == "stress":
        sc = ([scen(20, v, t) for t in ("flat", "mountain") for v in (30, 40)]
              + [scen(50, v, t) for t in ("flat", "mountain") for v in (10, 20)]
              + [scen(20, v, t, mob=mob) for t in ("flat", "mountain") for v in (10, 20)
                 for mob in ("rwp", "zigzag")]
              + [scen(20, v, t, src=8, rate=2.0) for t in ("flat", "mountain") for v in (10, 20)])
        meths = CORE
    else:
        raise ValueError(part)
    for s, seed, m in itertools.product(sc, TEST_SEEDS, meths):
        jobs.append(dict(s, part=part, seed=seed, method=m))
    return jobs


def one_run(job):
    from sim.network import SimConfig, Simulator
    from sim_methods import all_methods, stage8_variants
    n = job["n_uav"]
    cfg = SimConfig(n_uav=n, speed=job["speed"], area=1000.0 * np.sqrt(n / 10.0),
                    mobility=job["mobility"], n_sources=job["n_sources"],
                    status_rate=job["status_rate"],
                    terrain_path=DEM if job["terrain"] == "mountain" else None)
    if job["part"] == "tune":
        meth = method_from(job["method"], json.loads(job["config"]))
    else:
        reg = dict(all_methods())
        reg.update(stage8_variants())
        meth = reg[job["method"]]
    t0 = time.time()
    r = Simulator(cfg, meth, job["seed"]).run()
    r.update(job)
    r["runtime_s"] = time.time() - t0
    return r


def run_jobs(jobs, path, workers, key):
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path)
        done = set(map(tuple, prev[key].astype(str).values))
    todo = [j for j in jobs if tuple(str(j[k]) for k in key) not in done]
    print(f"  {len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to go, "
          f"{workers} workers", flush=True)
    if not todo:
        return
    t0 = time.time()
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(one_run, todo, chunksize=1), 1):
            pd.DataFrame([r]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"    {k}/{len(todo)}  {el / 60:.1f} min elapsed, "
                      f"~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)


def do_tune(workers, seeds):
    grid = tune_grid()
    jobs = []
    for name, cfgs in grid.items():
        for kw in cfgs:
            for s in tune_scenarios():
                for seed in seeds:
                    jobs.append(dict(s, part="tune", seed=seed, method=name,
                                     config=json.dumps(kw, sort_keys=True)))
    run_jobs(jobs, TUNE_RUNS, workers, KEY + ["config"])
    d = pd.read_csv(TUNE_RUNS)
    d = d[d.seed.isin(seeds)]
    best = {}
    print("\n  Tuned baselines (training seeds; objective: highest mean PDR, ties -> lower overhead)")
    for name, g in d.groupby("method"):
        agg = g.groupby("config").agg(pdr=("pdr", "mean"), hello=("hello_Bps_per_node", "mean"),
                                      n=("pdr", "size"))
        agg = agg.sort_values(["pdr", "hello"], ascending=[False, True])
        best[name] = json.loads(agg.index[0])
        print(f"    {name:32s} {agg.index[0]:32s} PDR {agg.pdr.iloc[0]:.4f}  HELLO {agg.hello.iloc[0]:.1f} B/s")
    with open(BASE_PARAMS, "w") as fh:
        json.dump(best, fh, indent=2)
    print(f"  -> {BASE_PARAMS}")


def report():
    if not os.path.exists(RUNS):
        return
    d = pd.read_csv(RUNS)
    cols = ["pdr", "hello_Bps_per_node", "outage_%", "detect_delay_s", "early_warning_%", "route_change_%"]
    pd.set_option("display.width", 250)
    for part, g in d.groupby("part"):
        print(f"\n== {part} ({len(g)} runs)")
        print(g.groupby("method")[cols].mean().round(3).sort_values("pdr").to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["tune", "main", "ablation", "sweep", "stress", "all"], default="all")
    ap.add_argument("--quick", action="store_true", help="1 seed per part, writes to *_quick.csv")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    args = ap.parse_args()
    global RUNS, TUNE_RUNS, BASE_PARAMS, TEST_SEEDS
    if args.quick:
        RUNS, TUNE_RUNS = "results/stage8_runs_quick.csv", "results/stage8_tune_quick.csv"
        TEST_SEEDS = [0]
    os.makedirs("results", exist_ok=True)
    if not os.path.exists("results/sim_params.json"):
        sys.exit("results/sim_params.json not found: run stage 4 tuning first.")
    parts = ["tune", "main", "ablation", "sweep", "stress"] if args.part == "all" else [args.part]
    t0 = time.time()
    for p in parts:
        print(f"\n### part: {p}", flush=True)
        if p == "tune":
            if args.quick:
                print("  (quick: tuning skipped, published defaults used)")
                continue
            do_tune(args.workers, TRAIN_SEEDS)
        else:
            jobs = part_jobs(p)
            if args.quick:   # one scenario per part is enough for a smoke test
                first = {k: jobs[0][k] for k in ("n_uav", "speed", "terrain", "mobility")}
                jobs = [j for j in jobs if all(j[k] == v for k, v in first.items())]
            run_jobs(jobs, RUNS, args.workers, KEY)
    report()
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Send results/stage8_runs.csv "
          f"and results/baseline_params.json.")


if __name__ == "__main__":
    main()
