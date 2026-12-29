"""Paired 5 by 5 experiments for the subspace clustering benchmark.

Training sees only shuffled observations. Test scores use the planted labels.
The two profiles share the subspaces, coefficients, white draws and row order.
The 'noisy oracle' alone is given low-noise indices and their classes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import adssc
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

import cdsl
from cdsl import _learning as model

RATIOS = np.linspace(1, 300, 5)
COUNTS = np.rint(6 * np.linspace(1, 50, 5)).astype(int)
PROFILES = ("isotropic", "diagonal")
D, K, R = 100, 2, 3
SEED = 29100000


def design(row, col, trial, *, diagnostic_signal=False):
    """Return the two noisy arrays, class and group keys, profile and bases."""
    if not (0 <= row < 5 and 0 <= col < 5 and 0 <= trial < 100):
        raise ValueError((row, col, trial))
    seed = SEED + (5 * row + col) * 100 + trial
    rng = np.random.default_rng(seed)
    count = 6 + int(COUNTS[col])
    y = np.repeat(np.arange(K), count)
    quiet = np.tile(np.arange(count) < 6, K)
    power = np.where(quiet, 0.1, 0.1 * RATIOS[row])
    bases = np.stack([np.linalg.qr(rng.standard_normal((D, R)))[0] for _ in range(K)])
    coeff = rng.uniform(-10.0, 10.0, (len(y), R))
    clean = np.einsum("nij,nj->ni", bases[y], coeff)
    noise = rng.standard_normal(clean.shape) * np.sqrt(power[:, None])
    profile = rng.permutation(np.geomspace(0.25, 4, D))
    profile /= np.mean(profile)
    order = rng.permutation(len(y))
    mat = [(clean + noise)[order], (clean + noise * np.sqrt(profile))[order]]
    result = seed, mat, y[order], quiet[order], profile, bases
    return (*result, clean[order]) if diagnostic_signal else result


def tsc(x, k, seed, q=24):
    """Thresholded angular graph. Use at most n-1 nonself neighbors."""
    u = model.unit(x)
    n = len(x)
    q = min(q, n - 1)
    affin = np.clip(np.abs(u @ u.T), 0.0, 1.0)
    np.fill_diagonal(affin, -1.0)
    near = np.argpartition(-affin, q - 1, axis=1)[:, :q]
    w = np.zeros_like(affin)
    ii = np.arange(n)[:, None]
    w[ii, near] = np.exp(-2 * np.arccos(affin[ii, near]))
    w += w.T
    d = w.sum(1) ** (-0.5)
    z = eigh(d[:, None] * w * d, subset_by_index=(n - k, n - 1))[1]
    return KMeans(k, n_init=10, random_state=seed).fit_predict(model.unit(z))


def oracle(x, y, quiet):
    """With the benchmark's extra information, fit only six rows per class."""
    p = []
    for c in range(K):
        u = np.linalg.svd(x[(y == c) & quiet], full_matrices=False)[2][:R].T
        p.append(np.sum((x @ u) ** 2, axis=1))
    return np.column_stack(p).argmax(1)


def extend(x, idx, labels, d, *, feedback=True):
    """Apply exactly the same class update to a supplied reference partition."""
    out = np.empty(len(x), int)
    out[idx] = labels
    if len(idx) < len(x):
        _, assign = model.moments(x, idx, labels, d, K, R, feedback=feedback)
        rest = np.setdiff1d(np.arange(len(x)), idx)
        out[rest] = assign(x[rest] / np.sqrt(d))
    return out


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def tag(seed, idx):
    return f"s{seed}p{idx}"


def writecsv(path, items):
    rows = list(items)
    if not rows:
        raise ValueError("Empty output")
    with path.open("w", encoding="utf8", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def fmt_labels(v):
    """One character per input row. Prevent spreadsheets treating this as numeric."""
    return "b" + "".join(str(int(c)) for c in v)


def binary_errors(y, z, quiet):
    if z.shape != y.shape or not np.isin(z, [0, 1]).all():
        raise ValueError("Invalid assignments")
    miss = z != y
    if miss.sum() * 2 > len(y):
        miss = ~miss
    return {
        "wrong": int(miss.sum()),
        "quiet_wrong": int(miss[quiet].sum()),
        "error": 100 * miss.mean(),
    }


def compare(item):
    row, col, trial, work = item
    seed, mat, y, quiet, _profile, _ = design(row, col, trial)
    jobs = []
    for i, x in enumerate(mat):
        key = tag(seed, i)
        with threadpool_limits(limits=1):
            start = time.perf_counter()
            z, _, prior, info = cdsl.fit(x, K, R, seed)
            elapsed = time.perf_counter() - start
            idx = info["idx"]
            d = prior.d
            scaled = x / np.sqrt(d)
            winners = {"CDSL": z}
            winners["TSC"] = tsc(x, K, seed)
            winners["ADSSC"] = adssc.predict(x, K, seed)
            full_graph = np.arange(len(x))

            # Fix the metric in all reference-set and feedback ablations.
            def refit(ids, md, ridge_factor=1.0, feedback=True, *, x=x):
                ref = model.global_graph(
                    x[ids] / np.sqrt(md), K, R, seed, ridge_factor=ridge_factor
                )[0]
                return extend(x, ids, ref, md, feedback=feedback)

            ident = np.array_equal(x, scaled)
            winners["TSC_scale"] = winners["TSC"] if ident else tsc(scaled, K, seed)
            winners["ADSSC_scale"] = (
                winners["ADSSC"] if ident else adssc.predict(scaled, K, seed)
            )
            winners["uniform"] = z if ident else refit(idx, np.ones(D))
            winners["all_graph"] = z if len(idx) == len(x) else refit(full_graph, d)
            winners["no_transform"] = refit(idx, d, ridge_factor=0.0)
            winners["no_update"] = extend(x, idx, z[idx], d, feedback=False)
            energy, _ = model.anchors(x, K, R)
            winners["raw_energy"] = (
                z if np.array_equal(energy, idx) else refit(energy, d)
            )
            weighted, ordinary, _, ranks, diag_err = model.orthogonal_scores(x, K, R)
            plain, _ = model.select(ordinary, x, K, R)
            winners["ordinary_score"] = (
                z if np.array_equal(plain, idx) else refit(plain, d)
            )
            # Only the oracle controls use the key array in fitting.
            winners["oracle"] = oracle(x, y, quiet)
            winners["oracle_scale"] = (
                winners["oracle"] if ident else oracle(scaled, y, quiet)
            )
            np.savez(
                work / f"{key}.npz",
                **winners,
                idx=idx,
                profile=d,
                weighted=weighted,
                ordinary=ordinary,
                ranks=ranks,
                diag_err=diag_err,
                gap=info["gap"],
                elapsed=elapsed,
                dual=info["dual_error"],
                smooth=int(info["smooth"]),
                plain_equal=int(np.array_equal(np.sort(plain), np.sort(idx))),
            )
        for kind, arr in [("raw", x), ("scaled", scaled), ("ref", scaled[idx])]:
            if kind == "scaled" and ident:
                continue
            if kind == "ref" and len(idx) == len(x):
                continue
            np.ascontiguousarray(arr, dtype="<f8").tofile(work / f"{key}_{kind}.bin")
            jobs.append(" ".join([key, kind, str(len(arr)), str(seed), digest(arr)]))
    return jobs


PYMETHODS = (
    "CDSL",
    "TSC",
    "ADSSC",
    "TSC_scale",
    "ADSSC_scale",
    "uniform",
    "all_graph",
    "no_transform",
    "no_update",
    "raw_energy",
    "ordinary_score",
    "oracle",
    "oracle_scale",
)
BASES = ("KSS", "ALP1", "EKSS", "ALP", "ALP_alt")


def gather(item):
    row, col, trial, work = item
    seed, mat, _y, quiet, profile, _ = design(row, col, trial)
    scores = []
    for i, x in enumerate(mat):
        key = tag(seed, i)
        with np.load(work / f"{key}.npz") as saved:
            ids = saved["idx"]
            d = saved["profile"]
            z = {name: saved[name] for name in PYMETHODS}
            scaled = x / np.sqrt(d)
            ident = np.array_equal(x, scaled)
            base = {
                "profile": PROFILES[i],
                "row": row,
                "col": col,
                "trial": trial,
                "seed": seed,
                "ratio": RATIOS[row],
                "count": int(COUNTS[col]),
                "n": len(x),
                "nref": len(ids),
                "nquiet": int(quiet[ids].sum()),
                "gap": float(saved["gap"]),
                "smooth": int(saved["smooth"]),
                "profile_identity": int(ident),
                "plain_equal": int(saved["plain_equal"]),
                "diag_err": float(saved["diag_err"]),
                "dual_err": float(saved["dual"]),
                "profile_rmse": np.sqrt(np.mean((d - (profile if i else 1.0)) ** 2)),
                "input_sha": digest(x),
                "scaled_sha": digest(scaled),
            }
            seconds = {"CDSL": float(saved["elapsed"])}

            def read(kind, arr, name, *, key=key):
                if hashlib.sha256(
                    (work / f"{key}_{kind}.bin").read_bytes()
                ).hexdigest() != digest(arr):
                    raise ValueError("Mismatched Julia input")
                timing, bits = (
                    (work / f"{key}_{kind}_{name}.lab")
                    .read_text(encoding="ascii")
                    .strip()
                    .split()
                )
                vv = np.fromiter(map(int, bits), dtype=int)
                if len(vv) != len(arr) or not np.isin(vv, [0, 1]).all():
                    raise ValueError("Invalid Julia labels")
                return float(timing), vv

            for name in BASES:
                seconds[name], z[name] = read("raw", x, name)
            for name in ("ALP", "ALP_alt", "EKSS"):
                key2 = name + "_scale"
                if ident:
                    z[key2] = z[name]
                else:
                    seconds[key2], z[key2] = read("scaled", scaled, name)
            if len(ids) == len(x):
                z["ALP_reference"] = z["ALP_scale"]
            else:
                _, v = read("ref", scaled[ids], "ALP")
                z["ALP_reference"] = extend(x, ids, v, d)
            scores.append((base, z, seconds))
    return scores


def finish(inputs, out, smoke):
    controls = []
    rows = []
    for row, col, t, path in inputs:
        _, _, y, quiet, _, _ = design(row, col, t)
        for base, labels, seconds in gather((row, col, t, path)):
            controls.append(base)
            for method, lab in labels.items():
                rows.append(
                    dict(
                        seed=base["seed"],
                        profile=base["profile"],
                        method=method,
                        **binary_errors(y, lab, quiet),
                        seconds=seconds.get(method, ""),
                        labels=fmt_labels(lab),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if smoke else ""
    writecsv(out / f"landscape{suffix}.csv", rows)
    writecsv(out / f"landscape_cases{suffix}.csv", controls)
    print("completed", len(controls), "arrays", len(rows), "partitions", flush=True)


def all_jobs(smoke, work):
    # Round-robin coverage of the grid, including the largest n in smoke testing.
    trials = [
        (i, j, t, work) for t in range(100) for j in (0, 4, 3, 1, 2) for i in range(5)
    ]
    return [trials[t] for t in (0, 2, 8)] if smoke else trials


def parallel_fit(args):
    def run(i):
        subprocess.run(
            [
                args.julia,
                "--threads=1",
                f"--project={args.project}",
                HERE / "ensemble.jl",
                args.work,
                args.cache / "raw",
                str(i),
                str(args.workers),
            ],
            check=True,
        )

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, range(args.workers)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--project", type=Path, default=HERE / "julia")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    p.add_argument("--stage", choices=["prepare", "fit", "score", "all"], default="all")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and at least one worker")
    a.work.mkdir(exist_ok=True, parents=True)
    trials = all_jobs(a.smoke, a.work)
    if a.stage in ("all", "prepare"):
        lines = []
        with ProcessPoolExecutor(a.workers) as pool:
            for pos, jobs in enumerate(pool.map(compare, trials, chunksize=1), 1):
                lines.extend(jobs)
                if pos % 25 == 0 or pos == len(trials):
                    print("paired arrays", pos, len(trials), flush=True)
        (a.work / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    if a.stage in ("all", "fit"):
        parallel_fit(a)
    if a.stage in ("all", "score"):
        with threadpool_limits(limits=1):
            finish(trials, a.out, a.smoke)


if __name__ == "__main__":
    main()
