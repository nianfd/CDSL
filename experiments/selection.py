"""Frozen reference-selection checks in docs/design_checks.md.

`prepare` writes features without labels or variance metadata. `fit` calls
the same Julia runner as the preprocessing study. No selector uses test data.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import h5py
import landscape as g
import numpy as np
import spectra as sp
from threadpoolctl import threadpool_limits

RATIOS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 75.75)
START = 34600000
QSTART = 1842200
MODES = ("supplied", "centered")


def cases(kind, smoke=False):
    if kind == "qso":
        for seed in range(QSTART, QSTART + (1 if smoke else 50)):
            for mode in MODES:
                for source in ("original", "quartiles"):
                    yield source, seed, mode, -1
    else:
        for j in range(5):
            for t in range(100):
                for ri in range(len(RATIOS)):
                    if smoke and (j, t, ri) not in ((0, 0, 0), (2, 1, 3), (4, 2, 6)):
                        continue
                    for label in g.PROFILES:
                        yield "grid", START + 100 * j + t, label, ri


def tag(job):
    case, seed, mode, ri = job
    return f"{case}_{seed}_{mode}_{ri}"


def simulate(seed, mode, ri):
    """Same law/order of draws as landscape.design, with paired ratio changes."""
    j, _ = divmod(seed - START, 100)
    assert 0 <= j < 5 and mode in g.PROFILES and 0 <= ri < len(RATIOS)
    n2 = int(g.COUNTS[j])
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(g.K), 6 + n2)
    quiet = np.tile(np.arange(6 + n2) < 6, g.K)
    basis = np.stack(
        [np.linalg.qr(rng.standard_normal((g.D, g.R)))[0] for _ in range(g.K)]
    )
    a = rng.uniform(-10, 10, (len(y), g.R))
    clean = np.einsum("nij,nj->ni", basis[y], a)
    power = np.where(quiet, 0.1, 0.1 * RATIOS[ri])
    noise = rng.standard_normal(clean.shape) * np.sqrt(power[:, None])
    d = rng.permutation(np.geomspace(0.25, 4, g.D))
    d /= d.mean()
    if mode == "isotropic":
        d = np.ones(g.D)
    order = rng.permutation(len(y))
    x = (clean + noise * np.sqrt(d))[order]
    return x, y[order], quiet[order], power[order], d, basis


@lru_cache(maxsize=2)
def pools(public):
    bank = np.random.default_rng(1842000)
    ys, vs = [], []
    for name in ("astroData_z1", "astroData_z2_bal"):
        with h5py.File(public / (name + ".jld"), "r") as f:
            y, v = f["Yfull"][()], f["vfull"][()]
            assert y.shape[0] == len(v) and np.all(v > 0) and np.all(np.diff(v) >= 0)
            if name.endswith("_bal"):
                y = y[:, 50:-50]
            ids = bank.choice(len(v), 2500, replace=False)
            ys.append(y[ids])
            vs.append(v[ids])
    return np.stack(ys), np.stack(vs)


def measured(public, source, seed, mode):
    """Use common pooled limits, no noise injection, and no flux-based cuts."""
    data, proxy = pools(public)
    lo, hi = np.quantile(proxy, [0.25, 0.75], method="linear")
    rng = np.random.default_rng(seed)
    indices = []
    for j in range(2):
        if source == "original":
            ids = rng.choice(2500, 400, replace=False)
        else:
            assert source == "quartiles"
            lower = np.flatnonzero(proxy[j] <= lo)
            upper = np.flatnonzero(proxy[j] >= hi)
            ids = np.r_[
                rng.choice(lower, 200, replace=False),
                rng.choice(upper, 200, replace=False),
            ]
        assert len(np.unique(ids)) == 400
        indices.extend(j * 2500 + ids)
    order = rng.permutation(800)
    chosen = np.asarray(indices)[order]
    y = chosen // 2500
    v = proxy.ravel()[chosen]
    x = data.reshape(5000, 181)[chosen]
    if mode == "centered":
        x = x - x.mean(axis=1, keepdims=True)
    else:
        assert mode == "supplied"
    if source == "quartiles":
        assert np.all((v <= lo) | (v >= hi))
        assert np.all(np.bincount(y[v <= lo]) == 200)
    return x, y, v <= lo, v, chosen


def load(job, cache):
    case, seed, mode, ri = job
    if case == "grid":
        return simulate(seed, mode, ri)
    return measured(cache / "public", case, seed, mode)


def controls(x, d):
    return {"raw": x, "scaledunit": g.model.unit(x / np.sqrt(d))}


def prepare(item):
    job, cache, work = item
    key = tag(job)
    group = "grid" if job[0] == "grid" else "qso"
    q = 24 if group == "grid" else 50
    with threadpool_limits(limits=1):
        x = load(job, cache)[0]
        scores = g.model.orthogonal_scores(x, 2, 3)
        _, d, _, _ = g.model.parameters(x, 2, 3, scores, "full")
        lines = []
        for label, arr in controls(x, d).items():
            sha = g.digest(arr)
            fp = work / f"{key}_{label}.bin"
            np.ascontiguousarray(arr, dtype="<f8").tofile(fp)
            lines.append(
                f"{key} {group} {label} {arr.shape[1]} {len(x)} {job[1]} {q} {sha}"
            )
        return lines


def read_alp(work, job, label, arr):
    q = 24 if job[0] == "grid" else 50
    file = work / f"{tag(job)}_{label}_{q}.lab"
    sha, _, labels = file.read_text("ascii").split()
    assert sha == g.digest(arr)
    z = np.array([int(x) for x in labels], int)
    assert len(z) == len(arr) and np.isin(z, [0, 1]).all()
    return z


def run_julia(a, work):
    def launch(i):
        subprocess.run(
            [
                a.julia,
                "--startup-file=no",
                "--threads=1",
                f"--project={a.project}",
                g.HERE / "preprocess.jl",
                work,
                a.cache / "raw",
                str(i),
                str(a.workers),
            ],
            check=True,
        )

    with ThreadPoolExecutor(a.workers) as workers:
        list(workers.map(launch, range(a.workers)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "cache", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    p.add_argument("--project", type=Path, default=g.HERE / "julia")
    p.add_argument("--case", choices=("qso", "grid"), required=True)
    p.add_argument("--stage", choices=("prepare", "fit", "score", "all"), default="all")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and a positive worker count")
    sp.verify_inputs(a)
    tasks = list(cases(a.case, a.smoke))
    work = a.work / (a.case + ("_demo" if a.smoke else ""))
    work.mkdir(parents=True, exist_ok=True)
    print("selection", a.case, a.stage, len(tasks), "inputs", flush=True)
    if a.stage in ("prepare", "all"):
        lines = []
        with ProcessPoolExecutor(a.workers) as pool:
            for i, block in enumerate(
                pool.map(prepare, ((job, a.cache, work) for job in tasks), chunksize=3),
                1,
            ):
                lines.extend(block)
                if i % 100 == 0:
                    print("ready", i, flush=True)
        assert len(lines) == len(set(lines)) == 2 * len(tasks)
        (work / "inputs.txt").write_text(
            "\n".join(lines) + "\n", encoding="ascii", newline="\n"
        )
        print("Distinct Julia fits", len(lines), flush=True)
    if a.stage in ("fit", "all"):
        run_julia(a, work)
    if a.stage in ("score", "all"):
        from selection_score import score_all

        score_all(a, work, tasks)


if __name__ == "__main__":
    main()
