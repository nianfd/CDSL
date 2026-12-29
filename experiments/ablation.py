"""Controls for the two estimates and for the use of nonreference rows.

Reuse the inputs, class budget and seed of each landscape fit. These variants
alter one step and do not tune the proposed estimator on the comparison.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from landscape import (
    PROFILES,
    D,
    K,
    R,
    all_jobs,
    binary_errors,
    design,
    digest,
    extend,
    model,
    tag,
    writecsv,
)
from scipy.linalg import eigh
from scipy.special import softmax
from threadpoolctl import threadpool_limits


def unmix(x, ranks):
    """Return marginal residual powers before and after the Hadamard solve."""
    u = model.unit(x)
    before = np.zeros(D)
    after = np.zeros(D)
    for ids, q in zip(
        np.array_split(np.arange(len(x)), len(ranks)), ranks, strict=True
    ):
        other = np.delete(u, ids, 0)
        v = eigh(other.T @ other, subset_by_index=(D - K * R, D - 1))[1][:, ::-1][:, :q]
        proj = np.eye(D) - v @ v.T
        projected = np.sum((x[ids] @ proj) ** 2, 0)
        before += projected
        after += np.linalg.solve(proj * proj, projected)
    return before / len(x), after / len(x)


def equal_update(x, idx, lab, d):
    """Keep the responsibilities and powers but use a unit multiplier."""
    tr = x / np.sqrt(d)
    ref = tr[idx]
    rest = np.setdiff1d(np.arange(len(x)), idx)
    if not len(rest):
        return lab
    ends = tr[rest]
    prior, _ = model.moments(x, idx, lab, d, K, R, feedback=False)
    factors = prior.F / np.sqrt(d)[None, :, None]
    theta = np.linalg.norm(factors[0]) ** 2 / R
    high = prior.nu[1]
    chi = 0.5 * (theta / (theta + high) / high)

    def log_scores(u):
        return chi * np.stack([np.sum((ends @ b) ** 2, 1) for b in u], 1) + np.log(
            prior.pi
        )

    u = factors / np.sqrt(theta)
    rho = softmax(log_scores(u), axis=1)

    def basis(j):
        c = ref[lab == j]
        s = c.T @ c + (ends.T * rho[:, j]) @ ends
        return eigh(s, subset_by_index=(D - R, D - 1))[1]

    updated = [basis(j) for j in range(K)]
    out = np.empty(len(x), int)
    out[idx] = lab
    out[rest] = log_scores(updated).argmax(1)
    return out


def run(item):
    row, col, t, work = item
    seed, mats, y, quiet, shape, _ = design(row, col, t)
    results = []
    with threadpool_limits(limits=1):
        for i, x in enumerate(mats):
            key = tag(seed, i)
            np.testing.assert_array_equal(
                np.fromfile(work / f"{key}_raw.bin", dtype="<f8").reshape(x.shape), x
            )
            with np.load(work / f"{key}.npz") as f:
                d = f["profile"]
                idx = f["idx"]
                orig = f["CDSL"]
                assert not int(f["smooth"])
                before, after = unmix(x, f["ranks"])
                np.testing.assert_allclose(
                    model._normalize_profile(np.maximum(after, 0), len(x)),
                    d,
                    rtol=2e-10,
                    atol=1e-12,
                )
                actual = shape if i else np.ones(D)

                def run_fit(ids, md, *, x=x, d=d, orig=orig, idx=idx):
                    if np.array_equal(ids, idx) and np.array_equal(md, d):
                        return orig
                    l = model.global_graph(x[ids] / np.sqrt(md), K, R, seed)[0]
                    return extend(x, ids, l, md)

                def loss(lab, *, y=y, quiet=quiet):
                    return binary_errors(y, lab, quiet)["wrong"]

                record = {
                    "seed": seed,
                    "profile": PROFILES[i],
                    "input_sha": digest(x),
                    "CDSL": loss(orig),
                }
                for name, metric in (
                    ("raw_power", model._normalize_profile(np.mean(x * x, 0), len(x))),
                    ("residual", model._normalize_profile(before, len(x))),
                    ("corrected", d),
                ):
                    record[name + "_rmse"] = np.sqrt(np.mean((metric - actual) ** 2))
                    record[name] = loss(run_fit(idx, metric))
                take = (
                    np.random.default_rng(seed + 10000000).choice(
                        len(x), size=len(idx), replace=False
                    )
                    if len(idx) < len(x)
                    else idx
                )
                record["random"] = loss(run_fit(take, d))
                record["unit_weight"] = loss(equal_update(x, idx, orig[idx], d))
                record["reference_wrong"] = int(
                    min((orig[idx] != y[idx]).sum(), (orig[idx] == y[idx]).sum())
                )
                record["random_min"] = np.bincount(y[take], minlength=K).min()
                for name, cutoff in (
                    ("gap125", 1.25),
                    ("gap175", 1.75),
                    ("gap200", 2.00),
                ):
                    ids, _ = model.select(f["weighted"], x, K, R, cutoff=cutoff)
                    record[name] = loss(run_fit(ids, d))
                    record[name + "_changed"] = int(not np.array_equal(ids, idx))
                results.append(record)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for q, records in enumerate(
            pool.map(run, all_jobs(a.smoke, a.work), chunksize=2), 1
        ):
            rows.extend(records)
            if q % 100 == 0:
                print("grid", q, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    writecsv(a.out / ("ablation_demo.csv" if a.smoke else "ablation.csv"), rows)
    print("validated", len(rows), "cases")


if __name__ == "__main__":
    main()
