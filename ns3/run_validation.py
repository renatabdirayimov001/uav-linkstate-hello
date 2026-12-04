"""Run the ns-3 cross-validation grid in parallel (resumable). Standard library only.

Usage (inside WSL, from the repository root):
    python3 ns3/run_validation.py --ns3 ~/ns-3-dev --quick     # 1 seed, ~5 min
    python3 ns3/run_validation.py --ns3 ~/ns-3-dev             # full grid
Every finished run is stored as one CSV file in results/ns3/runs/; finished runs are
skipped on restart. All rows are merged into results/ns3_runs.csv at the end.
"""
import argparse
import csv
import glob
import itertools
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(ROOT, "results", "ns3", "runs")
MERGED = os.path.join(ROOT, "results", "ns3_runs.csv")

SCENARIOS = [  # (terrain, N, speed)
    ("flat", 20, 10.0),
    ("mountain", 20, 20.0),
    ("flat", 30, 20.0),
]
METHODS = ["Fixed_1s", "OLSR_SLD", "Fuzzy", "Proposed_fixed1", "Proposed_fixed1.5",
           "Proposed_fixed2", "Proposed_adaptive"]


def install(ns3):
    """Copy the program into scratch/ and build it."""
    dst = os.path.join(ns3, "scratch", "uav-hello")
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "ns3", "uav-hello.cc"), dst)
    subprocess.run(["./ns3", "build", "uav-hello"], cwd=ns3, check=True)
    exe = glob.glob(os.path.join(ns3, "build", "scratch", "uav-hello", "*uav-hello*"))
    if not exe:
        sys.exit("uav-hello executable not found after the build")
    return exe[0]


def run_one(job):
    exe, terr, n, v, seed, meth = job
    tag = f"{terr}_{n}_{v:g}_{seed}_{meth}"
    out = os.path.join(RUN_DIR, tag + ".csv")
    if os.path.exists(out):
        return tag, 0.0, "skip"
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    args = [exe, f"--nUav={n}", f"--speed={v}", f"--terrain={terr}", f"--seed={seed}",
            f"--method={meth}", f"--out={tmp}"]
    if terr == "mountain":
        args.append(f"--terrainFile={os.path.join(ROOT, 'ns3', 'terrain', f'terrain_{n}.txt')}")
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        return tag, time.time() - t0, "FAILED: " + (r.stderr or r.stdout)[-300:]
    os.replace(tmp, out)
    return tag, time.time() - t0, "ok"


def merge():
    rows = []
    for f in sorted(glob.glob(os.path.join(RUN_DIR, "*.csv"))):
        with open(f, newline="") as fh:
            rows.extend(csv.DictReader(fh))
    if rows:
        with open(MERGED, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} runs -> {MERGED}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3", default=os.path.expanduser("~/ns-3-dev"))
    ap.add_argument("--quick", action="store_true", help="seed 0 only")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    for terr, n, _ in SCENARIOS:
        if terr == "mountain":
            grid = os.path.join(ROOT, "ns3", "terrain", f"terrain_{n}.txt")
            if not os.path.exists(grid):
                sys.exit(f"missing {grid}: run scripts/export_terrain_grid.py first")
    exe = install(a.ns3)
    os.makedirs(RUN_DIR, exist_ok=True)
    seeds = [0] if a.quick else range(a.seeds)
    jobs = [(exe, t, n, v, s, m) for (t, n, v), s, m in itertools.product(SCENARIOS, seeds, METHODS)]
    print(f"{len(jobs)} runs, {a.workers} workers")
    t0, done = time.time(), 0
    with Pool(a.workers) as pool:
        for tag, dt, status in pool.imap_unordered(run_one, jobs):
            done += 1
            if status != "skip":
                el = (time.time() - t0) / 60
                print(f"  {done}/{len(jobs)}  {tag}  {dt:.0f} s  {status}  ({el:.1f} min elapsed)",
                      flush=True)
    merge()


if __name__ == "__main__":
    main()
