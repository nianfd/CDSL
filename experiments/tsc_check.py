"""Threshold raw inner products as in the released synthetic benchmark script.

The normalized angular version is retained in landscape.py for comparison.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import landscape as g
import spectra
from threadpoolctl import threadpool_limits


def run(item):
    row, col, trial, _ = item
    seed, mats, y, quiet, _, _ = g.design(row, col, trial)
    entries = []
    with threadpool_limits(limits=1):
        for i, x in enumerate(mats):
            z = spectra.tsc_direct(x, seed, 24)
            entries.append(
                dict(
                    seed=seed,
                    profile=g.PROFILES[i],
                    input_sha=g.digest(x),
                    method="TSC_raw",
                    labels=g.fmt_labels(z),
                    **g.binary_errors(y, z, quiet),
                )
            )
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for entry in pool.map(run, g.all_jobs(a.smoke, None), chunksize=3):
            rows.extend(entry)
    g.writecsv(a.out / ("threshold_demo.csv" if a.smoke else "threshold.csv"), rows)
    print("TSC", len(rows), "matches", flush=True)


if __name__ == "__main__":
    main()
