"""Stage 10: experiments for the revision after the two Q1 reviews (parallel, resumable).

Usage (from the repository root, Windows PowerShell or WSL):
    python experiments/stage10.py --quick          # smoke test, ~10 min
    python experiments/stage10.py                  # everything, in priority order
    python experiments/stage10.py --part main      # one part only

Parts, in the order they run (each finished run is appended to results/stage10_runs.csv,
so the script can be stopped and restarted at any time; finished runs are skipped):
  calib     manoeuvre term sigma_man of the LET bound on training seeds 100-102
  tune      RFC 3626 hysteresis (scaling, interval) and the speed cap v_ref of the adaptive
            interval, training seeds 100-102            -> results/stage10_params.json
  main      180-scenario grid, all baselines + RFC 3626 + revised proposed variants
  sweep     fixed-interval curve of the estimator, with and without early Degrading
  stress    30/40 m/s, N = 50, random waypoint, zigzag, 4x traffic (+ speed cap)
  iabl      ablation of the interval rule
  a2a       air-to-air channel sensitivity (n, sigma, LoS-dependent K; same mean range)
  group     reference-point group mobility (formations of 5 UAVs)
  curves    PDR-overhead curves of the baselines (scale / interval sweep)
  sens      sensitivity of the design constants (penalty, H, tau_sw, confidence level)
  dt        simulator time step 0.05 s vs 0.1 s
  coverage  coverage of the lifetime bound on test seeds (flat + mountain)
"""
import argparse
import itertools
import json
import os
import subprocess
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
RUNS = "results/stage10_runs.csv"
TUNE_RUNS = "results/stage10_tune_runs.csv"
REV = "results/stage10_params.json"
TRAIN_SEEDS = [100, 101, 102]
TEST_SEEDS = list(range(10))
KEY = ["part", "n_uav", "speed", "terrain", "mobility", "n_sources", "status_rate", "channel",
       "dt", "seed", "method"]
PARTS = ["calib", "tune", "main", "sweep", "stress", "iabl", "a2a", "group", "curves", "sens",
         "dt", "coverage"]

CHANNELS = {
    "afar": {},                                                       # n 2.67, sigma 6.6 dB
    "a2a_n2.0_s2": dict(n_exp=2.0, sigma_db=2.0, r_eff_target=None, k_nlos_db=0.0),
    "a2a_n2.3_s4": dict(n_exp=2.3, sigma_db=4.0, r_eff_target=None, k_nlos_db=0.0),
    "afar_losK": dict(k_nlos_db=0.0),
}

BASES = ["OLSR (HELLO 2 s)", "Fixed HELLO 1 s", "EE-Hello", "OLSR-SLD", "LET-CDF",
         "Prediction-error (SFA-OLSR)", "Fuzzy beacon (ABNT)", "RFC 3626 hysteresis"]
PROP = ["Proposed (fixed T = 1 s)", "Proposed (adaptive T)"]
FIXED_T = [f"Proposed (fixed T = {T:g} s)" for T in (1.5, 2.0, 3.0)]


def r_eff_afar():
    from sim.channel import Channel
    ch = Channel(2, np.random.default_rng(0))
    return 10 ** ((ch.ptx - ch.noise - ch.snr50 - ch.pl0) / (10 * ch.n))


def channel_cfg(name):
    c = dict(CHANNELS[name])
    if "r_eff_target" in c:
        c["r_eff_target"] = r_eff_afar()           # same mean range as the AFAR fit
    return c


def scen(n, v, terr, mob="gauss_markov", src=4, rate=1.0, ch="afar", dt=0.1):
    return dict(n_uav=n, speed=float(v), terrain=terr, mobility=mob, n_sources=src,
                status_rate=rate, channel=ch, dt=dt)


def grid(ns, vs, terrs=("flat", "mountain"), **kw):
    return [scen(n, v, t, **kw) for t in terrs for n in ns for v in vs]


def part_jobs(part):
    from sim_methods import revision_methods
    allm = list(revision_methods())
    if part == "main":
        sc = grid((10, 20, 30), (5, 10, 20))
        meths = BASES + PROP + ["Proposed (adaptive T, own interval)",
                                "Proposed (adaptive T, legacy bound)",
                                "Proposed (adaptive T, speed cap)"]
    elif part == "sweep":
        sc = grid((10, 20, 30), (10, 20))
        meths = ([f"Proposed (fixed T = {T:g} s)" for T in (1.5, 2.0, 2.5, 3.0)]
                 + [m for m in allm if m.endswith("early degrade)")])
    elif part == "stress":
        sc = (grid((20,), (30, 40)) + grid((50,), (10, 20))
              + [s for mob in ("rwp", "zigzag") for s in grid((20,), (10, 20), mob=mob)]
              + grid((20,), (10, 20), src=8, rate=2.0))
        meths = BASES[1:] + PROP + ["Proposed (adaptive T, speed cap)"]
    elif part == "iabl":
        sc = grid((20,), (10, 20))
        meths = [m for m in allm if m.startswith("IAbl:")]
    elif part == "sens":
        sc = grid((20,), (10, 20))
        meths = [m for m in allm if m.startswith("Sens:")]
    elif part == "a2a":
        sc = [s for ch in CHANNELS if ch != "afar" for s in grid((20,), (10, 20), ch=ch)]
        meths = ["Fixed HELLO 1 s", "OLSR-SLD", "Fuzzy beacon (ABNT)", "RFC 3626 hysteresis"] \
            + PROP + FIXED_T
    elif part == "group":
        sc = grid((10, 20, 30), (10, 20), mob="group")
        meths = ["Fixed HELLO 1 s", "OLSR-SLD", "Prediction-error (SFA-OLSR)",
                 "Fuzzy beacon (ABNT)", "RFC 3626 hysteresis"] + PROP + FIXED_T
    elif part == "curves":
        sc = grid((10, 20, 30), (10, 20))
        meths = [m for m in allm if "(scale " in m or m.startswith("Fixed HELLO") and "(k =" in m]
    elif part == "dt":
        sc = [scen(20, 20, "flat", dt=dt) for dt in (0.05, 0.1)]
        meths = ["Fixed HELLO 1 s", "RFC 3626 hysteresis"] + PROP + FIXED_T[:2]
    else:
        raise ValueError(part)
    return [dict(s, part=part, seed=seed, method=m)
            for s, seed, m in itertools.product(sc, TEST_SEEDS, meths)]


def make_cfg(job):
    from sim.network import SimConfig
    n = job["n_uav"]
    return SimConfig(n_uav=n, speed=job["speed"], area=1000.0 * np.sqrt(n / 10.0),
                     mobility=job["mobility"], n_sources=job["n_sources"],
                     status_rate=job["status_rate"], dt=job["dt"],
                     channel=channel_cfg(job["channel"]),
                     terrain_path=DEM if job["terrain"] == "mountain" else None)


def one_run(job):
    from sim.network import Simulator
    from sim_methods import proposed_params, proposed_rev, rfc3626, revision_methods
    if job["part"] == "tune":
        kw = json.loads(job["config"])
        if job["method"] == "RFC 3626 hysteresis":
            meth = rfc3626(**kw)
        else:
            meth = proposed_rev(proposed_params(), adaptive=True, **kw)
    else:
        meth = revision_methods()[job["method"]]
    t0 = time.time()
    r = Simulator(make_cfg(job), meth, job["seed"]).run()
    r.update(job)
    r["runtime_s"] = time.time() - t0
    return r


def run_jobs(jobs, path, workers, key):
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path)
        done = set(map(tuple, prev[key].astype(str).values))
    todo = [j for j in jobs if tuple(str(j[k]) for k in key) not in done]
    # longest runs first keeps all workers busy until the end
    todo.sort(key=lambda j: -j["n_uav"] / j["dt"])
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


def do_tune(workers):
    jobs = []
    rfc = [dict(scaling=s, t_fixed=T) for s in (0.3, 0.5, 0.7) for T in (1.0, 2.0)]
    for kw in rfc:
        for s in grid((10,), (10, 20)):
            for seed in TRAIN_SEEDS:
                jobs.append(dict(s, part="tune", seed=seed, method="RFC 3626 hysteresis",
                                 config=json.dumps(kw, sort_keys=True)))
    caps = [dict(tmax_vref=v) for v in (10.0, 15.0, 20.0, 30.0)]
    for kw in caps:
        for s in grid((20,), (10, 20, 30, 40)):
            for seed in TRAIN_SEEDS:
                jobs.append(dict(s, part="tune", seed=seed, method="speed cap",
                                 config=json.dumps(kw, sort_keys=True)))
    run_jobs(jobs, TUNE_RUNS, workers, KEY + ["config"])
    d = pd.read_csv(TUNE_RUNS)
    prm = json.load(open(REV)) if os.path.exists(REV) else {}
    print("\n  Tuning on training seeds (objective: highest mean PDR, ties -> lower overhead)")
    for name, g in d.groupby("method"):
        agg = g.groupby("config").agg(pdr=("pdr", "mean"), hello=("hello_Bps_per_node", "mean"))
        agg = agg.sort_values(["pdr", "hello"], ascending=[False, True])
        print(agg.round(4).to_string())
        best = json.loads(agg.index[0])
        if name == "RFC 3626 hysteresis":
            prm["RFC 3626 hysteresis"] = best
        else:
            prm["tmax_vref"] = best["tmax_vref"]
    json.dump(prm, open(REV, "w"), indent=2)
    print(f"  -> {REV}: {prm}")


def coverage(workers, quick):
    cmd = [sys.executable, "experiments/stage10_coverage.py", "--workers", str(workers)]
    if quick:
        cmd += ["--seeds", "1"]
    subprocess.run(cmd + ["--part", "test"], check=True)


def report():
    if not os.path.exists(RUNS):
        return
    d = pd.read_csv(RUNS)
    cols = ["pdr", "hello_Bps_per_node", "control_Bps_per_node", "outage_%",
            "detect_censored_s", "false_down_%", "T_mean_s", "T_at_min_%"]
    pd.set_option("display.width", 250)
    for part, g in d.groupby("part"):
        print(f"\n== {part} ({len(g)} runs)")
        print(g.groupby("method")[cols].mean().round(3).sort_values("hello_Bps_per_node").to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=PARTS + ["all"], default="all")
    ap.add_argument("--quick", action="store_true", help="1 seed, 1 scenario per part, *_quick.csv")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    args = ap.parse_args()
    global RUNS, TUNE_RUNS, TEST_SEEDS, TRAIN_SEEDS
    if args.quick:
        RUNS, TUNE_RUNS = "results/stage10_runs_quick.csv", "results/stage10_tune_quick.csv"
        TEST_SEEDS, TRAIN_SEEDS = [0], [100]
    os.makedirs("results", exist_ok=True)
    if not os.path.exists(DEM):
        print(f"WARNING: {DEM} not found - mountain runs will fail.")
    parts = PARTS if args.part == "all" else [args.part]
    t0 = time.time()
    for p in parts:
        print(f"\n### part: {p}", flush=True)
        if p == "calib":
            if args.quick:
                print("  (quick: calibration skipped, default sigma_man used)")
                continue
            if os.path.exists(REV) and "sigma_man" in json.load(open(REV)):
                print("  already calibrated:", json.load(open(REV))["sigma_man"])
                continue
            cmd = [sys.executable, "experiments/stage10_coverage.py", "--part", "calib",
                   "--workers", str(args.workers)]
            subprocess.run(cmd, check=True)
        elif p == "tune":
            if args.quick:
                print("  (quick: tuning skipped, defaults used)")
                continue
            do_tune(args.workers)
        elif p == "coverage":
            coverage(args.workers, args.quick)
        else:
            jobs = part_jobs(p)
            if args.quick:
                first = {k: jobs[0][k] for k in ("n_uav", "speed", "terrain", "mobility", "channel")}
                jobs = [j for j in jobs if all(j[k] == v for k, v in first.items())]
            run_jobs(jobs, RUNS, args.workers, KEY)
    report()
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Send results/stage10_runs.csv, "
          f"results/stage10_tune_runs.csv, results/stage10_params.json and "
          f"results/stage10_coverage*.csv")


if __name__ == "__main__":
    main()
