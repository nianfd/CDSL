"""Post-fit checks on the same measured spectra and fixed Table 4 variants.

No tuning or choice between metrics. The first permutation is the one
specified for the primary order check. Four further permutations measure
its variability. For Indian Pines, only training rows may be permuted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import landscape as g
import numpy as np
import selection as audit
import spectra as sp
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


def affinity(x, d, k, r, use_j):
    """Replay the exact balance problem for the archived metric ablation."""
    n = len(x)
    u = g.model.unit(x / np.sqrt(d))
    eig, vec = eigh(u.T @ u)
    b = u @ (vec / np.sqrt(1 + np.maximum(eig, 0) * (use_j * 4 * k / n)))
    b /= np.sqrt(np.sum(b * b) / n)
    return g.model.balance(np.abs(b @ b.T), max(0.5, 2 * k * r / n))


def edge_mass(w, y, k):
    """Actual class-balanced off-block mass of a symmetric graph."""
    indicators = np.eye(k)[y]
    counts = indicators.sum(axis=0)
    assert min(counts) > 0
    totals = indicators.T @ (w @ indicators)
    off = totals.sum(axis=1) - np.diag(totals)
    return float(np.mean(off / counts))


def records(cache, smoke):
    for job in audit.cases("qso", smoke):
        kind, seed, mode, _ = job
        x, y = audit.load(job, cache)[:2]
        yield kind, seed, mode, x, y, len(x), 2, 3
    for seed in range(1842100, 1842100 + (1 if smoke else 10)):
        x, y, n, k, r, _ = sp.arrays(cache / "public", "pines", seed, "training_mean")
        yield "pines", seed, "training_mean", x, y, n, k, r


def run(job, geometry_only=False):
    kind, seed, mode, x, y, n, k, r = job
    if geometry_only and kind == "quartiles":
        return [], []
    train = x[:n]
    stats = g.model.orthogonal_scores(train, k, r)
    ids, d, gap, smooth = g.model.parameters(train, k, r, stats, "full")
    tr = g.model.unit(train)
    curve = float(np.mean((np.diff(tr, n=2, axis=1) / 2) ** 2) / np.mean(tr**2))
    assert smooth == (curve < 0.75)
    fixed = {
        "case": kind,
        "source": mode,
        "seed": seed,
        "input_sha": sp.digest(x),
        "n": n,
        "base_nref": len(ids),
        "base_gap": gap,
        "smooth_stat": curve,
    }
    a = []
    b = []
    if kind != "quartiles":
        assert smooth and len(ids) == n
        residual = g.model._normalize_profile(np.maximum(stats[2], 0), n)
        for name, metric, use_j in (
            ("CDSL_check", d, 1),
            ("uniform", np.ones_like(d), 1),
            ("pooled", residual, 1),
            ("no_transform", d, 0),
            ("uniform_no_transform", np.ones_like(d), 0),
        ):
            w, _, err = affinity(train, metric, k, r, use_j)
            # Score the CE in the same Windows or Linux environment as W.
            train_labels, transfer, degree = g.model.global_graph(
                train / np.sqrt(metric), k, r, seed, ridge_factor=use_j
            )
            assert abs(degree - err) < 1e-10
            full = (
                train_labels
                if n == len(x)
                else np.r_[train_labels, transfer(x[n:] / np.sqrt(metric))]
            )
            omega = edge_mass(w, y[:n], k)
            a.append(
                dict(
                    **fixed,
                    method=name,
                    band_sd=float(np.std(metric)),
                    band_sha=sp.digest(metric),
                    dual=err,
                    omega=omega,
                    ce=sp.match(y, full, k)[0]["error"],
                    labels=sp.encode(full),
                )
            )
    if geometry_only:
        return a, []
    for j in range(6):
        code = seed + 52000000 + (j - 1) * 1000000
        perm = np.random.default_rng(code).permutation(n) if j else np.arange(n)
        lab, transfer, prior, info = g.cdsl.fit(
            train[perm], k, r, seed, stats=None if j else stats
        )
        z = lab[np.argsort(perm)]
        if n < len(x):
            z = np.r_[z, transfer(x[n:])]
        if j == 0:
            initial = z
        members = perm[info["idx"]]
        b.append(
            dict(
                **fixed,
                rep=j,
                permutation=code if j else "",
                gap=info["gap"],
                nref=len(members),
                count_changes=len(np.setxor1d(ids, members)),
                d_change=float(np.linalg.norm(prior.d - d) / np.sqrt(len(d))),
                label_change=sp.match(initial, z, k)[0]["error"],
                ce=sp.match(y, z, k)[0]["error"],
                class_counts=" ".join(map(str, np.bincount(y[members], minlength=k))),
            )
        )
    return a, b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--geometry-only",
        action="store_true",
        help="Replay the graphs only, preserving permutation records",
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    checks = []
    orders = []
    with threadpool_limits(limits=1):
        for i, job in enumerate(records(args.cache, args.smoke), 1):
            a, b = run(job, args.geometry_only)
            checks.extend(a)
            orders.extend(b)
            if i % 10 == 0:
                print("measured", i, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if args.smoke else ""
    g.writecsv(args.out / f"geometry{suffix}.csv", checks)
    if not args.geometry_only:
        g.writecsv(args.out / f"permutation{suffix}.csv", orders)
    print("edges", len(checks), "orders", len(orders), flush=True)


if __name__ == "__main__":
    main()
