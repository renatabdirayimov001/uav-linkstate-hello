"""List the files of the AERPAW A2A dataset and preview the first table.

Run after extracting DATASET.tar.gz into data/raw/:
    python scripts/inspect_aerpaw.py > results/inspect.txt
"""
import os
import sys

import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
TABLE_EXT = (".csv", ".txt", ".log", ".tsv")

print(f"# Files under {ROOT}\n")
total = 0
for dirpath, _, files in os.walk(ROOT):
    for name in sorted(files)[:20]:
        path = os.path.join(dirpath, name)
        size = os.path.getsize(path)
        total += size
        print(f"{path}  ({size / 1e6:.2f} MB)")
    if len(files) > 20:
        print(f"... and {len(files) - 20} more files in {dirpath}")
print(f"\nTotal listed: {total / 1e9:.2f} GB\n")

for dirpath, _, files in os.walk(ROOT):
    for name in sorted(files):
        if name.lower().endswith(TABLE_EXT):
            path = os.path.join(dirpath, name)
            print(f"# Preview of {path}\n")
            try:
                df = pd.read_csv(path, nrows=10, sep=None, engine="python")
                print(df.to_string())
                print(f"\nColumns: {list(df.columns)}")
            except Exception:
                with open(path, errors="ignore") as fh:
                    print(fh.read(2000))
            sys.exit(0)

print("No table files found. Send the README of the dataset.")
