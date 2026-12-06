"""Stage 11: extended ns-3 experiments (parallel, resumable).

Usage (inside WSL, from the repository root, with the venv active):
    python ns3/run_stage11.py --ns3 ~/ns-3-dev --quick      # 1 seed per part, ~10 min
    python ns3/run_stage11.py --ns3 ~/ns-3-dev              # everything
    python ns3/run_stage11.py --ns3 ~/ns-3-dev --part core  # one part

Every run uses the realistic configuration unless stated otherwise:
threshold preamble detection (4 dB, -90 dBm), TC messages transmitted on the channel,
calibrated LET bound (sigma_man from results/stage10_params.json).

Parts (in the order they run):
  realism  stage-9 grid and methods, legacy bound, with preamble detection + TC on air
           (isolates the effect of the more realistic PHY/control model on stage 9)
  core     8 scenarios (flat/mountain x N 20/30 x 10/20 m/s), all methods incl.
           RFC 3626 hysteresis and the fixed-interval curves with/without early Degrading
  oracle   mountain scenarios with oracle miss detection (tests the timeout hypothesis)
  group    reference-point group mobility (formations of 5)
  speed    30 and 40 m/s
  load     8 sources at 4 and 16 status packets/s (channel load / airtime)
  fair     stage 12: timeout + soft penalties, Kalman three-stage and NHDP + DAT metric in
           the core scenarios (tuned settings from results/stage12_params.json)
Each finished run is one CSV in results/ns3/stage11/; all rows are merged into
results/ns3_stage11_runs.csv at the end.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(ROOT, "results", "ns3", "stage11")
MERGED = os.path.join(ROOT, "results", "ns3_stage11_runs.csv")
PARTS = ["realism", "core", "oracle", "group", "speed", "load", "fair", "final"]

OLD = ["Fixed_1s", "OLSR_SLD", "Fuzzy", "Proposed_fixed1", "Proposed_fixed1.5",
       "Proposed_fixed2", "Proposed_adaptive"]
CURVE_ED = ["Proposed_fixed1_ed", "Proposed_fixed1.5_ed", "Proposed_fixed2_ed",
            "Proposed_fixed3_ed"]
BASE = ["Fixed_1s", "OLSR_SLD", "Fuzzy", "RFC3626"]


def sigma_man():
    p = os.path.join(ROOT, "results", "stage10_params.json")
    return json.load(open(p)).get("sigma_man", 4.0) if os.path.exists(p) else 4.0


def fair_methods():
    """Stage-12 baselines with their tuned settings (results/stage12_params.json)."""
    p = os.path.join(ROOT, "results", "stage12_params.json")
    prm = json.load(open(p)) if os.path.exists(p) else {}
    ts = prm.get("Timeout + soft penalties", dict(k=2, penalty=1.5))
    ka = prm.get("Kalman three-stage", dict(k=2, penalty=1.5))
    da = prm.get("NHDP + DAT metric", dict(k=3))
    pp = prm.get("Proposed (fixed T = 1 s)", dict(penalty=1.5))["penalty"]
    out = [f"TimeoutSoft_k{ts['k']}_p{ts['penalty']:g}", f"Kalman_k{ka['k']}_p{ka['penalty']:g}",
           f"DAT_k{da['k']}"]
    if pp != 1.5:      # the proposed method with its tuned Degrading penalty
        out += [f"Proposed_fixed1_pen{pp:g}", f"Proposed_adaptive_pen{pp:g}"]
    return out


def jobs_for(part, seeds):
    real = dict(preamble=1, tcTx=1, bound="calibrated", sigmaMan=sigma_man())
    J = []

    def add(terr, n, v, meths, **opt):
        for s in seeds:
            for m in meths:
                J.append(dict(part=part, terrain=terr, nUav=n, speed=v, seed=s, method=m, **opt))
    if part == "realism":
        for terr, n, v in [("flat", 20, 10), ("mountain", 20, 20), ("flat", 30, 20)]:
            add(terr, n, v, OLD, preamble=1, tcTx=1, bound="legacy")
    elif part == "core":
        for terr in ("flat", "mountain"):
            for n in (20, 30):
                for v in (10, 20):
                    add(terr, n, v, BASE + ["Proposed_fixed1", "Proposed_fixed1.5",
                                            "Proposed_fixed2", "Proposed_fixed3"]
                        + CURVE_ED + ["Proposed_adaptive"], **real)
    elif part == "oracle":
        for n, v in [(20, 10), (20, 20), (30, 20)]:
            add("mountain", n, v, CURVE_ED + ["Proposed_adaptive"], oracleMiss=1, **real)
    elif part == "group":
        for terr in ("flat", "mountain"):
            for v in (10, 20):
                add(terr, 20, v, ["Fixed_1s", "OLSR_SLD", "RFC3626"] + CURVE_ED
                    + ["Proposed_adaptive"], mobility="group", **real)
    elif part == "speed":
        for terr in ("flat", "mountain"):
            for v in (30, 40):
                add(terr, 20, v, BASE + ["Proposed_fixed1_ed", "Proposed_adaptive"], **real)
    elif part == "load":
        for v in (10, 20):
            for rate in (4, 16):
                add("flat", 20, v, BASE + CURVE_ED + ["Proposed_adaptive"],
                    nSources=8, statusRate=rate, **real)
    elif part == "final":
        # stage 14: the ten-seed tuning selections in the core scenarios
        for terr in ("flat", "mountain"):
            for n in (20, 30):
                for v in (10, 20):
                    add(terr, n, v, ["TimeoutSoft_k4_p3", "Proposed_fixed1_pen2", "Proposed_adaptive_pen2"],
                        **real)
    elif part == "fair":
        # stage 12: same eight core scenarios, paired with the core runs of the same seeds
        for terr in ("flat", "mountain"):
            for n in (20, 30):
                for v in (10, 20):
                    add(terr, n, v, fair_methods(), **real)
    return J


def tag_of(j):
    keys = [k for k in sorted(j) if k not in ("part", "terrain", "nUav", "speed", "seed", "method")]
    extra = "_".join(f"{k}{j[k]}" for k in keys)
    return f"{j['part']}_{j['terrain']}_{j['nUav']}_{j['speed']:g}_{j['seed']}_{j['method']}_{extra}"


def install(ns3):
    dst = os.path.join(ns3, "scratch", "uav-hello")
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "ns3", "uav-hello.cc"), dst)
    subprocess.run(["./ns3", "build", "uav-hello"], cwd=ns3, check=True)
    exe = glob.glob(os.path.join(ns3, "build", "scratch", "uav-hello", "*uav-hello*"))
    if not exe:
        sys.exit("uav-hello executable not found after the build")
    return exe[0]


def terrain_files():
    need = [n for n in (20, 30) if not os.path.exists(
        os.path.join(ROOT, "ns3", "terrain", f"terrain_{n}.txt"))]
    if need:
        print("exporting terrain grids", need)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "export_terrain_grid.py"),
                        "--n"] + [str(n) for n in need], check=True)


def run_one(args):
    exe, j = args
    tag = tag_of(j)
    out = os.path.join(RUN_DIR, tag + ".csv")
    if os.path.exists(out):
        return tag, 0.0, "skip"
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    cmd = [exe] + [f"--{k}={v}" for k, v in j.items() if k != "part"] + [f"--out={tmp}"]
    if j["terrain"] == "mountain":
        cmd.append('--terrainFile=' + os.path.join(ROOT, 'ns3', 'terrain', 'terrain_%d.txt' % j['nUav']))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return tag, time.time() - t0, "FAILED: " + (r.stderr or r.stdout)[-300:]
    # add the part to the row
    with open(tmp) as fh:
        lines = fh.read().splitlines()
    with open(out, "w") as fh:
        fh.write(lines[0] + ",part\n" + lines[1] + f",{j['part']}\n")
    os.remove(tmp)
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
    ap.add_argument("--part", choices=PARTS + ["all"], default="all")
    ap.add_argument("--quick", action="store_true", help="seed 0 only")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    terrain_files()
    exe = install(a.ns3)
    os.makedirs(RUN_DIR, exist_ok=True)
    seeds = [0] if a.quick else list(range(a.seeds))
    parts = PARTS if a.part == "all" else [a.part]
    t00 = time.time()
    for p in parts:
        jobs = jobs_for(p, seeds)
        jobs.sort(key=lambda j: -(j["nUav"] * j.get("statusRate", 1)))
        print(f"\n### part: {p}  ({len(jobs)} runs, {a.workers} workers)", flush=True)
        t0, done = time.time(), 0
        with Pool(a.workers) as pool:
            for tag, dt, status in pool.imap_unordered(run_one, [(exe, j) for j in jobs]):
                done += 1
                if status.startswith("FAILED"):
                    print(f"  {tag}: {status}", flush=True)
                if done % 25 == 0 or done == len(jobs):
                    el = (time.time() - t0) / 60
                    print(f"    {done}/{len(jobs)}  {el:.1f} min elapsed, "
                          f"~{el / done * (len(jobs) - done):.0f} min left", flush=True)
    merge()
    print(f"Finished in {(time.time() - t00) / 60:.1f} min. "
          f"Send results/ns3_stage11_runs.csv")


if __name__ == "__main__":
    main()
