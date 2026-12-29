"""Matched ensembles in the two experiments represented by Figs. 2 and 3 of ALPCAHUS.

For 'grid', reuse the raw and scaled byte arrays prepared by landscape.py.
For 'size', vary the number of low-noise observations per class at fixed N2=500.
The 'cutoff' check holds the n=24 trials and ensemble starts fixed while
changing the number of retained affinities. The paper's grids use p=100.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
N1 = (5, 10, 20, 40, 80, 160)
N2 = 500
OFF = 29600000
METHODS = ("ALP20", "EKSS24")


def size_design(row, col, t):
    """Draw from the isotropic distribution with a varying quiet group."""
    assert 0 <= row < 5 and 0 <= col < 6 and 0 <= t < 100
    seed = OFF + 100 * (6 * row + col) + t
    rng = np.random.default_rng(seed)
    count = N1[col] + N2
    y = np.repeat(np.arange(g.K), count)
    quiet = np.tile(np.arange(count) < N1[col], g.K)
    bases = np.stack(
        [np.linalg.qr(rng.standard_normal((g.D, g.R)))[0] for _ in range(g.K)]
    )
    coeff = rng.uniform(-10, 10, (len(y), g.R))
    clean = np.einsum("nij,nj->ni", bases[y], coeff)
    x = (
        clean
        + rng.standard_normal(clean.shape)
        * np.sqrt(np.where(quiet, 0.1, 0.1 * g.RATIOS[row]))[:, None]
    )
    order = rng.permutation(len(y))
    return seed, x[order], y[order], quiet[order]


def size_cases(smoke):
    if smoke:
        return [(1, 0, 0), (4, 5, 0)]
    return [(i, j, t) for t in range(100) for j in range(6) for i in range(5)]


def prepare_size(item):
    row, col, t, work = item
    with threadpool_limits(limits=1):
        seed, x, _, _ = size_design(row, col, t)
        labels, _, _, report = g.cdsl.fit(x, g.K, g.R, seed)
        key = f"n{seed}"
        np.savez(
            work / (key + ".npz"),
            CDSL=labels,
            idx=report["idx"],
            dual=report["dual_error"],
            smooth=int(report["smooth"]),
            gap=report["gap"],
        )
        np.ascontiguousarray(x, dtype="<f8").tofile(work / (key + "_raw.bin"))
        return f"{key} raw {len(x)} {seed} {g.digest(x)}"


def prepare(a):
    if a.mode in ("grid", "cutoff"):
        manifest = (a.grid / "manifest.txt").read_text(encoding="ascii").splitlines()
        lines = [line for line in manifest if line.split()[1] in ("raw", "scaled")]
        expected = 2 * len(g.all_jobs(a.smoke, a.grid))
        assert sum(line.split()[1] == "raw" for line in lines) == expected
        if a.mode == "cutoff":
            lines = [line for line in lines if line.split()[1:3] == ["raw", "24"]]
            assert len(lines) == (4 if a.smoke else 1000)
    else:
        jobs = [(*it, a.work) for it in size_cases(a.smoke)]
        lines = []
        with ProcessPoolExecutor(a.workers) as pool:
            for j, line in enumerate(pool.map(prepare_size, jobs), 1):
                lines.append(line)
                if j % 100 == 0:
                    print("size arrays", j, flush=True)
    assert len({tuple(v.split()[:2]) for v in lines}) == len(lines)
    (a.work / (a.mode + ".txt")).write_text("\n".join(lines) + "\n", encoding="ascii")
    print("distinct inputs", len(lines), flush=True)


def score(a):
    def record(key, kind, arr, method):
        path = a.work / f"{key}_{kind}_{method}.lab"
        sha, seconds, z = path.read_text(encoding="ascii").split()
        assert sha == g.digest(arr)
        lab = np.fromiter(map(int, z), dtype=int)
        assert len(lab) == len(arr)
        return float(seconds), lab

    rows = []
    if a.mode == "size":
        for row, col, t in size_cases(a.smoke):
            seed, x, y, quiet = size_design(row, col, t)
            key = f"n{seed}"
            with np.load(a.work / (key + ".npz")) as saved:
                meta = {
                    "seed": seed,
                    "ratio": g.RATIOS[row],
                    "quiet": N1[col],
                    "n": len(x),
                    "input_sha": g.digest(x),
                    "nref": len(saved["idx"]),
                    "quiet_retained": quiet[saved["idx"]].sum(),
                    "gap": float(saved["gap"]),
                    "dual_err": float(saved["dual"]),
                    "smooth": int(saved["smooth"]),
                }
                labels = {"CDSL": saved["CDSL"]}
                for method in METHODS:
                    labels[method] = record(key, "raw", x, method)[1]
                for name, z in labels.items():
                    rows.append(
                        dict(
                            **meta,
                            method=name,
                            labels=g.fmt_labels(z),
                            **g.binary_errors(y, z, quiet),
                        )
                    )
    elif a.mode == "cutoff":
        for row, col, t, _ in g.all_jobs(a.smoke, a.grid):
            if col != 0:
                continue
            seed, mats, y, quiet, _, _ = g.design(row, col, t)
            for i, x in enumerate(mats):
                key = g.tag(seed, i)
                assert len(x) == 24
                for name in ("ALP_q06", "ALP_q12", "ALP_q24"):
                    _, z = record(key, "raw", x, name)
                    rows.append(
                        dict(
                            seed=seed,
                            profile=g.PROFILES[i],
                            ratio=g.RATIOS[row],
                            input_sha=g.digest(x),
                            method=name,
                            labels=g.fmt_labels(z),
                            **g.binary_errors(y, z, quiet),
                        )
                    )
    else:
        for row, col, t, work in g.all_jobs(a.smoke, a.grid):
            seed, mats, y, quiet, _, _ = g.design(row, col, t)
            for i, x in enumerate(mats):
                key = g.tag(seed, i)
                with np.load(work / f"{key}.npz") as saved:
                    scaled = x / np.sqrt(saved["profile"])
                for method in METHODS:
                    for suffix, arr in (("", x), ("_scale", scaled)):
                        kind = "raw" if np.array_equal(x, arr) else "scaled"
                        seconds, z = record(key, kind, arr, method)
                        rows.append(
                            dict(
                                seed=seed,
                                profile=g.PROFILES[i],
                                input_sha=g.digest(x),
                                fit_sha=g.digest(arr),
                                method=method + suffix,
                                labels=g.fmt_labels(z),
                                seconds=seconds,
                                **g.binary_errors(y, z, quiet),
                            )
                        )
    name = {"size": "quantity", "grid": "matched", "cutoff": "cutoff"}[a.mode]
    a.out.mkdir(parents=True, exist_ok=True)
    g.writecsv(a.out / (name + ("_demo.csv" if a.smoke else ".csv")), rows)
    print("scored", len(rows), "partitions", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["size", "grid", "cutoff"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--grid", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--project", type=Path, default=HERE / "julia")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    p.add_argument("--stage", choices=["all", "prepare", "fit", "score"], default="all")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    if a.mode in ("grid", "cutoff") and a.grid is None:
        raise ValueError("Specify landscape.py work folder with --grid")
    a.work.mkdir(parents=True, exist_ok=True)
    if a.stage in ("all", "prepare"):
        prepare(a)
    if a.stage in ("all", "fit"):

        def run(i):
            subprocess.run(
                [
                    a.julia,
                    "--threads=1",
                    f"--project={a.project}",
                    HERE / "matched.jl",
                    a.work,
                    a.cache / "raw",
                    a.grid or a.work,
                    a.mode,
                    str(i),
                    str(a.workers),
                ],
                check=True,
            )

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(run, range(a.workers)))
    if a.stage in ("all", "score"):
        with threadpool_limits(limits=1):
            score(a)


if __name__ == "__main__":
    main()
