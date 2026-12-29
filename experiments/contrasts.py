"""Measure pair and point-to-subspace contrasts on the same simulation arrays.

The class/group keys and noiseless directions below are used only for explanation.
No diagnostic is fed to a fitted method or used for parameter selection.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from landscape import (
    COUNTS,
    PROFILES,
    RATIOS,
    D,
    K,
    R,
    all_jobs,
    design,
    digest,
    model,
    tag,
    writecsv,
)
from scipy.integrate import quad
from threadpoolctl import threadpool_limits


def beta(variance):
    """Evaluate the Poisson mixture via a Laplace integral for U[-10,10]^r."""
    if variance <= 0:
        raise ValueError("Noise powers must be positive")

    def laplace(t):
        z = 10 * math.sqrt(max(0.0, 1 - t) / (2 * variance))
        term = math.sqrt(math.pi) * math.erf(z) / (2 * z) if z > 1e-9 else 1.0
        return (D / 2) * t ** (D / 2 - 1) * (1 - term**R)

    return quad(laplace, 0, 1, epsabs=1e-13, epsrel=1e-13)[0] / R


def projectors(bases, d):
    q = np.linalg.qr(bases / np.sqrt(d)[None, :, None])[0]
    return q @ q.transpose(0, 2, 1)


def moment_stats(unit, labels, mask):
    # Mean inner product squared is the Frobenius product of second moments.
    blocks = [unit[(labels == k) & mask] for k in range(K)]
    moments = np.array([a.T @ a / len(a) for a in blocks])
    # Remove the diagonal to sample distinct records within the same group.
    correction = 0.0
    for m, b in zip(moments, blocks, strict=True):
        correction += (np.sum(m * m) - np.mean(np.sum(b * b, axis=1) ** 2)) / (
            len(b) - 1
        )
    return moments[0] - moments[1], correction / K


def values(x, labels, quiet, d, bases):
    if K != 2:
        raise ValueError("The contrast code implements the two-class benchmark")
    u = model.unit(x / np.sqrt(d))
    low, fix_low = moment_stats(u, labels, quiet)
    high, fix_high = moment_stats(u, labels, ~quiet)
    Pi = projectors(bases, d)
    diff = Pi[0] - Pi[1]
    return {
        "aa": np.sum(low * low) / 2 + fix_low,
        "ab": np.sum(low * high) / 2,
        "bb": np.sum(high * high) / 2 + fix_high,
        "a": np.sum(low * diff) / 2,
        "b": np.sum(high * diff) / 2,
        "separation": np.sum(diff * diff) / 2,
    }


def analyze(spec):
    row, col, trial, work = spec
    seed, mat, y, quiet, profile, bases = design(row, col, trial)
    result = []
    for i, x in enumerate(mat):
        key = tag(seed, i)
        path = work / f"{key}_raw.bin"
        np.testing.assert_array_equal(
            np.fromfile(path, dtype="<f8").reshape(x.shape), x
        )
        with np.load(work / f"{key}.npz") as f:
            d = f["profile"]
            idx = f["idx"]
            true = profile if i else np.ones(D)
            row_dict = {
                "seed": seed,
                "profile": PROFILES[i],
                "ratio": RATIOS[row],
                "count": int(COUNTS[col]),
                "input_sha": digest(x),
                "nref": len(idx),
                "planted_retained": int(quiet[idx].sum()),
                "gap": float(f["gap"]),
                "min_rank": int(f["ranks"].min()),
                "max_rank": int(f["ranks"].max()),
            }
            for name, md in [
                ("true", true),
                ("unscaled", np.ones(D)),
                ("estimated", d),
            ]:
                for stat, val in values(x, y, quiet, md, bases).items():
                    row_dict[name + "_" + stat] = val
            for kind in ("weighted", "ordinary"):
                score = f[kind]
                row_dict[kind + "_a"] = score[quiet].mean()
                row_dict[kind + "_b"] = score[~quiet].mean()
            result.append(row_dict)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        raise ValueError("Use at least one worker")
    rows = []
    with (
        threadpool_limits(limits=1),
        ProcessPoolExecutor(max_workers=a.workers) as pool,
    ):
        for pair in pool.map(analyze, all_jobs(a.smoke, a.work), chunksize=8):
            rows.extend(pair)
    a.out.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if a.smoke else ""
    writecsv(a.out / f"contrasts{suffix}.csv", rows)
    theory = []
    for ratio in RATIOS:
        a1 = beta(0.1)
        a2 = beta(0.1 * ratio)
        theory.append(
            {
                "ratio": ratio,
                "beta_a": a1,
                "beta_b": a2,
                "point_ratio": a2 / a1,
                "pair_ratio": (a2 / a1) ** 2,
            }
        )
    writecsv(a.out / f"theory{suffix}.csv", theory)
    print("checked", len(rows), "arrays")


if __name__ == "__main__":
    main()
