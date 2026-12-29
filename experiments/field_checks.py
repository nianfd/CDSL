"""Paired controls for the graph on real data, and the native EKSS notebook setting.

The controls do not read any label to select a graph, a metric or a parameter.
The class-centered matrix is evaluated only in the input provenance check.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import spectra as sp
from threadpoolctl import threadpool_limits


def outcomes(case, source, seed, n, k, y, z, sha, name):
    meta = {"case": case, "source": source, "seed": seed, "method": name}
    parts = dict(**meta, input_sha=sha, labels=sp.encode(z))
    metrics = []
    all_stats, _ = sp.match(y, z, k)
    metrics.append(dict(**meta, scope="all", **all_stats))
    if len(y) > n:
        tr, pm = sp.match(y[:n], z[:n], k)
        ho, _ = sp.match(y[n:], z[n:], k, pm)
        for s, stat in (("training", tr), ("fixed", ho)):
            metrics.append(dict(**meta, scope=s, **stat))
    return metrics, parts


def run(item):
    case, seed, source, cache, work = item
    key = sp.key_of(case, seed, source)
    x, y, n, k, r, _ = sp.arrays(cache, case, seed, source)
    sha = sp.digest(x)
    if case == "pines":
        np.ascontiguousarray(x, dtype="<f8").tofile(work / (key + ".bin"))
    results = []
    labels = {}
    with threadpool_limits(limits=1):
        tr = x[:n]
        stats = sp.model.orthogonal_scores(tr, k, r)
        ids, d, _, smooth = sp.model.parameters(tr, k, r, stats, "full")
        if not (len(ids) == n and smooth):
            raise ValueError("Controls implement the full graph branch of these data")
        flat = np.ones_like(d)
        pooled = sp.model._normalize_profile(np.maximum(stats[2], 0), n)
        for name, profile, j, t in (
            ("CDSL_check", d, 1, 1),
            ("uniform", flat, 1, 1),
            ("no_transform", d, 0, 1),
            ("uniform_no_transform", flat, 0, 1),
            ("pooled", pooled, 1, 1),
            ("half_transform", d, 0.5, 1),
            ("twice_transform", d, 2, 1),
            ("half_tau", d, 1, 0.5),
            ("twice_tau", d, 1, 2),
        ):
            z, transfer, _ = sp.model.global_graph(
                tr / np.sqrt(profile), k, r, seed, ridge_factor=j, tau_factor=t
            )
            if len(x) > n:
                z = np.r_[z, transfer(x[n:] / np.sqrt(profile))]
            labels[name] = z
        if case == "qso":
            labels["TSC_unit"] = sp.tsc_direct(sp.model.unit(tr), seed)
    for name, z in labels.items():
        results.append(outcomes(case, source, seed, n, k, y, z, sha, name))
    return (f"{key} {seed} {sha}" if case == "pines" else None), results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--project", type=Path, default=sp.HERE / "julia")
    p.add_argument("--julia", default="julia")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    sp.verify_inputs(a)
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = list(sp.tasks(a.cache, a.work, a.smoke))
    entries = []
    manifests = []
    with ProcessPoolExecutor(a.workers) as pool:
        for j, (m, items) in enumerate(pool.map(run, jobs), 1):
            entries.extend(items)
            if m:
                manifests.append(m)
            if j % 10 == 0:
                print("graph controls", j, flush=True)
    (a.work / "pines.txt").write_text("\n".join(manifests) + "\n", encoding="ascii")
    subprocess.run(
        [
            a.julia,
            "--threads=1",
            f"--project={a.project}",
            sp.HERE / "field_checks.jl",
            a.work,
            a.cache / "raw",
        ],
        check=True,
    )
    for case, seed, source, cache, work in jobs:
        if case != "pines":
            continue
        key = sp.key_of(case, seed, source)
        x, y, n, k, _, _ = sp.arrays(cache, case, seed, source)
        pred = np.fromfile(work / (key + ".pred"), dtype="<i4")
        entries.append(
            outcomes(case, source, seed, n, k, y, pred, sp.digest(x), "EKSS64q")
        )
    metrics = [row for rows, _ in entries for row in rows]
    parts = [v for _, v in entries]
    tail = "_demo.csv" if a.smoke else ".csv"
    sp.writecsv(a.out / ("field_checks" + tail), metrics)
    sp.writecsv(a.out / ("field_labels" + tail), parts)
    print("partitions", len(parts), flush=True)


if __name__ == "__main__":
    main()
