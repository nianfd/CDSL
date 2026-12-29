"""Replay the upstream quasar pools and Indian Pines split.

The fixed indices belong to the upstream notebooks. The randomized draws and
model seeds were not saved by the authors. Here they are fixed and archived.
This check uses the as-released arrays, without any change of centering.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from spectra import (
    CUBE_SHA,
    HERE,
    cdsl,
    decode,
    digest,
    encode,
    match,
    verify_inputs,
    writecsv,
)
from threadpoolctl import threadpool_limits


def rows(cache, indices):
    root = cache / "public"
    with h5py.File(root / "astroData_z1.jld", "r") as f:
        low = f["Yfull"][()]
    with h5py.File(root / "astroData_z2_bal.jld", "r") as f:
        bal = f["Yfull"][()][:, 50:-50]
    assert low.shape == (5928, 181) and bal.shape == (2705, 181)
    lab = loadmat(root / "truth.mat")["indian_pines_gt"].ravel(order="F")
    mask = lab > 0
    y = lab[mask].astype(int) - 1
    cube = loadmat(root / "original_data.mat")["indian_pines_corrected"]
    raw = cube.reshape(-1, 200, order="F")[mask].astype(float)
    scene = raw - np.array([raw[y == k].mean(0) for k in range(16)])[y]
    assert digest(scene) == CUBE_SHA

    def parse(text, size, total):
        idx = np.array([int(j) - 1 for j in text.split()])
        assert len(idx) == len(set(idx)) == size
        assert 0 <= idx.min() and idx.max() < total
        return idx

    with indices.open(encoding="ascii") as f:
        items = list(csv.DictReader(f))
    assert len(items) == 151
    for record in items:
        name = record["case"]
        if name == "scene":
            assert record["seed"] == "123" and record["index_b"] == ""
            sel = parse(record["index_a"], len(y), len(y))
            for rep in range(10):
                yield name, 123 + rep, scene[sel], y[sel], 2500, 16, 5
        else:
            assert name in ("spectrum200", "spectrum400")
            n = int(name[-3:])
            ia = parse(record["index_a"], n, len(bal))
            ib = parse(record["index_b"], n, len(low))
            yield (
                name,
                int(record["seed"]),
                np.vstack((bal[ia], low[ib])),
                np.repeat([0, 1], n),
                2 * n,
                2,
                3,
            )


def verify(cache, out, strict=False):
    with (out / "upstream.csv").open(encoding="utf8") as f:
        scores = list(csv.DictReader(f))
    examples = list(rows(cache, out / "source_indices.csv"))
    assert len(scores) == len(examples) * 2 == 320
    assert len({(a, b) for a, b, *_ in examples}) == 160
    mismatch = 0
    for j, (name, seed, x, y, n, k, rank) in enumerate(examples):
        for i, method in enumerate(("ALP", "CDSL")):
            row = scores[2 * j + i]
            assert (row["case"], int(row["seed"]), row["method"]) == (
                name,
                seed,
                method,
            )
            sha = digest(x)
            assert row["input_sha"] == scores[2 * j]["input_sha"]
            mismatch += int(sha != row["input_sha"])
            z = decode(row["labels"])
            stats, _ = match(y, z, k)
            for key, val in stats.items():
                assert abs(val - float(row[key])) < 1e-10
    if strict:
        assert mismatch == 0
    print(
        "Verified 160 paired release checks. Input byte differences:",
        mismatch,
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--project", type=Path, default=HERE / "julia")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    verify_inputs(a)
    cmd = [
        a.julia,
        "--threads=1",
        f"--project={a.project}",
        HERE / "replay.jl",
        a.work,
        a.cache / "raw",
    ]
    subprocess.run([*cmd, "indices"], check=True)
    ind = a.out / "source_indices.csv"
    ind.write_bytes((a.work / ind.name).read_bytes())
    manifest = []
    trials = []
    with threadpool_limits(limits=1):
        for name, seed, x, y, n, k, rank in rows(a.cache, ind):
            z, extend, _, _ = cdsl.fit(x[:n], k, rank, seed)
            if n < len(y):
                z = np.r_[z, extend(x[n:])]
            key = f"{name}_{seed}"
            view = np.ascontiguousarray(x, dtype="<f8")
            sha = digest(view)
            view.tofile(a.work / f"{key}.bin")
            manifest.append(f"{key} {seed} {x.shape[1]} {len(x)} {sha}")
            trials.append((name, seed, key, sha, y, z, k))
    (a.work / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")

    def fit(j):
        subprocess.run([*cmd, "fit", str(j), str(a.workers)], check=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(fit, range(a.workers)))
    scores = []
    for name, seed, key, sha, y, z, k in trials:
        pred = np.fromfile(a.work / f"{key}.pred", dtype="<i4")
        for method, labels in (("ALP", pred), ("CDSL", z)):
            stats, _ = match(y, labels, k)
            scores.append(
                dict(
                    case=name,
                    seed=seed,
                    method=method,
                    input_sha=sha,
                    labels=encode(labels),
                    **stats,
                )
            )
    writecsv(a.out / "upstream.csv", scores)
    verify(a.cache, a.out, True)


if __name__ == "__main__":
    main()
