"""Isolate the ranking statistic on the upstream spectral-initialization design.

The 50-dimensional design and N1=6, N2=38*N1 follow the public notebook.
We use fresh independent noise draws and the same full ALPCAHUS ensemble
as on the main grid. The three rankings share the rest of the CDSL fit.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
from threadpoolctl import threadpool_limits

RATIOS = np.linspace(1.0, 300.0, 10)
P, N1, N2 = 50, 6, 228
START = 29830000


def design(row, t, *, diagnostic_signal=False):
    assert 0 <= row < 10 and 0 <= t < 100
    seed = START + 100 * row + t
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(2), N1 + N2)
    quiet = np.tile(np.arange(N1 + N2) < N1, 2)
    bases = np.stack([np.linalg.qr(rng.standard_normal((P, 3)))[0] for j in range(2)])
    clean = np.einsum("nij,nj->ni", bases[y], rng.uniform(-10, 10, (len(y), 3)))
    noisy = (
        clean
        + rng.standard_normal(clean.shape)
        * np.sqrt(np.where(quiet, 0.1, RATIOS[row] * 0.1))[:, None]
    )
    order = rng.permutation(len(y))
    result = seed, noisy[order], y[order], quiet[order]
    return (*result, clean[order]) if diagnostic_signal else result


def prepare(job):
    row, t, work = job
    seed, x, _, _ = design(row, t)
    key = f"z{seed}"
    with threadpool_limits(limits=1):
        stats = g.model.orthogonal_scores(x, 2, 3)
        labels, _, prior, info = g.cdsl.fit(x, 2, 3, seed, stats=stats)
        idx = info["idx"]
        stored = {"CDSL": labels, "CDSL_ref": idx}
        for name, values in (
            ("ordinary_score", stats[1]),
            ("raw_energy", np.sum(x * x, 1)),
        ):
            ids, _ = g.model.select(values, x, 2, 3)
            if np.array_equal(ids, idx):
                z = labels
            else:
                lab = g.model.global_graph(x[ids] / np.sqrt(prior.d), 2, 3, seed)[0]
                z = g.extend(x, ids, lab, prior.d)
            stored[name] = z
            stored[name + "_ref"] = ids
        np.savez(work / (key + ".npz"), **stored)
        np.ascontiguousarray(x, dtype="<f8").tofile(work / (key + "_raw.bin"))
    return f"{key} raw {len(x)} {seed} {g.digest(x)}"


def score(job):
    row, t, work = job
    seed, x, y, quiet = design(row, t)
    key = f"z{seed}"
    sha, _, z = (work / (key + "_raw_ALP20.lab")).read_text(encoding="ascii").split()
    assert sha == g.digest(x)
    rows = []
    with np.load(work / (key + ".npz")) as f:
        for name in ("ALP20", "raw_energy", "ordinary_score", "CDSL"):
            if name == "ALP20":
                lab = np.fromiter(map(int, z), dtype=int)
                size = kept = ""
            else:
                lab = f[name]
                idx = f[name + "_ref"]
                size = len(idx)
                kept = int(quiet[idx].sum())
            rows.append(
                dict(
                    seed=seed,
                    ratio=RATIOS[row],
                    input_sha=sha,
                    method=name,
                    nref=size,
                    nquiet=kept,
                    labels=g.fmt_labels(lab),
                    **g.binary_errors(y, lab, quiet),
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--project", type=Path, default=g.HERE / "julia")
    p.add_argument("--julia", default="julia")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--stage", choices=["prepare", "fit", "score", "all"], default="all")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    jobs = [(r, t, a.work) for t in range(100) for r in range(10)]
    if a.smoke:
        jobs = [jobs[1]]
    a.work.mkdir(exist_ok=True, parents=True)
    if a.stage in ("prepare", "all"):
        lines = []
        with ProcessPoolExecutor(a.workers) as pool:
            for item in pool.map(prepare, jobs):
                lines.append(item)
                if len(lines) % 100 == 0:
                    print("prepared", len(lines), flush=True)
        (a.work / "init.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    if a.stage in ("fit", "all"):

        def run(i):
            subprocess.run(
                [
                    a.julia,
                    "--threads=1",
                    f"--project={a.project}",
                    g.HERE / "matched.jl",
                    a.work,
                    a.cache / "raw",
                    a.work,
                    "init",
                    str(i),
                    str(a.workers),
                ],
                check=True,
            )

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(run, range(a.workers)))
    if a.stage in ("score", "all"):
        rows = [r for job in jobs for r in score(job)]
        a.out.mkdir(parents=True, exist_ok=True)
        g.writecsv(
            a.out / ("initialization_demo.csv" if a.smoke else "initialization.csv"),
            rows,
        )
        print(len(rows), "partitions scored", flush=True)


if __name__ == "__main__":
    main()
