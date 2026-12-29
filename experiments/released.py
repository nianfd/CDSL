"""Paired replay of the ALPCAHUS synthetic generator at its notebook dimension.

The publication reports dimension 100. The Julia notebooks in the public tree
specify dimension 50 and restart a seed within each group. Both fits here
read the same Julia arrays. The primary independent-noise grid is separate.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
from fetch import CODE, verify
from threadpoolctl import threadpool_limits


def score(job):
    work, line = job
    key, seed, sha, kind, dim, i, j, t, n1, n2, oracle = line.split()
    seed, dim, i, j, t, n1, n2, oracle = map(int, (seed, dim, i, j, t, n1, n2, oracle))
    n = 2 * (n1 + n2)
    x = np.fromfile(work / (key + ".bin"), dtype="<f8").reshape(n, dim)
    assert dim == 50 and g.digest(x) == sha
    z = np.fromfile(work / (key + ".lab"), dtype=np.uint8).astype(int)
    with threadpool_limits(limits=1):
        labels, _, _, info = g.cdsl.fit(x, 2, 3, seed)
    y = np.repeat(np.arange(2), n1 + n2)
    quiet = np.tile(np.arange(n1 + n2) < n1, 2)
    rows = []
    for name, pred in (("CDSL", labels), ("ALP20", z)):
        rows.append(
            dict(
                case=kind,
                seed=seed,
                row=i,
                col=j,
                trial=t,
                n1=n1,
                n2=n2,
                ratio=g.RATIOS[i - 1],
                n=n,
                dimension=dim,
                input_sha=sha,
                oracle_wrong=oracle,
                method=name,
                nref=len(info["idx"]) if name == "CDSL" else "",
                labels=g.fmt_labels(pred),
                **g.binary_errors(y, pred, quiet),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--project", type=Path, default=g.HERE / "julia")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    verify(a.cache, CODE, True)
    cmd = [
        a.julia,
        "--threads=1",
        f"--project={a.project}",
        g.HERE / "released.jl",
        a.work,
        a.cache / "raw",
    ]
    subprocess.run([*cmd, "data"], check=True)
    lines = (a.work / "jobs.txt").read_text(encoding="ascii").splitlines()
    assert len(lines) == 2000

    def fit(j):
        subprocess.run([*cmd, "fit", str(j), str(a.workers)], check=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(fit, range(a.workers)))
    result = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, rows in enumerate(
            pool.map(score, [(a.work, s) for s in lines], chunksize=2), 1
        ):
            result.extend(rows)
            if i % 200 == 0:
                print("Checked both partitions", i, flush=True)
    assert len(result) == 4000
    a.out.mkdir(exist_ok=True, parents=True)
    g.writecsv(a.out / "released.csv", result)


if __name__ == "__main__":
    main()
