"""Measure projector conditioning, signal leakage and sensitivity on existing trials.

Signal and label access is confined to scoring the fitted quantities. The
diagnostic uses the raw-coordinate projector, not the true scaled subspaces.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import initialization as init
import landscape as g
import numpy as np
import spectra as sp
from scipy.linalg import eigh, eigvalsh, solve
from threadpoolctl import threadpool_limits


def decomposition(x, k, r, stats, clean=None, quiet=None):
    n, p = x.shape
    u = g.model.unit(x)
    summaries = []
    scores, plain, pooled, ranks, _ = stats
    check = np.zeros(p)
    for number, (block, q) in enumerate(
        zip(np.array_split(np.arange(n), len(ranks)), ranks, strict=True)
    ):
        other = np.delete(u, block, axis=0)
        limit = min(len(other) - 1, k * r, p - 1)
        V = eigh(other.T @ other, subset_by_index=(p - limit, p - 1))[1][:, ::-1][:, :q]
        R = np.eye(p) - V @ V.T
        h = np.sum(V * V, axis=1)
        H = R * R
        spec = eigvalsh(H)
        assert h.max() < 0.5 and spec.min() > 0
        res = (x[block] @ R) ** 2
        psi, profile = solve(
            H, np.column_stack((np.full(p, 1 / p), res.sum(0))), assume_a="pos"
        ).T
        check += profile
        np.testing.assert_allclose(scores[block], res @ psi, rtol=1e-11)
        np.testing.assert_allclose(plain[block], res.sum(1) / (p - q), rtol=1e-11)
        record = {
            "block": number,
            "q": q,
            "h": h.max(),
            "condition": spec[-1] / spec[0],
            "rows": len(block),
            "original": "",
            "residual": "",
            "bias_low": "",
            "low": "",
            "bias_high": "",
            "high": "",
        }
        if clean is not None:
            signal = clean[block]
            leak = (signal @ R) ** 2
            power = leak @ psi
            valid = quiet[block]
            record.update(
                original=(signal * signal).sum(),
                residual=leak.sum(),
                bias_low=power[valid].sum(),
                low=valid.sum(),
                bias_high=power[~valid].sum(),
                high=(~valid).sum(),
            )
        summaries.append(record)
    np.testing.assert_allclose(check / n, pooled, rtol=1e-11, atol=1e-13)
    return summaries


def capture(x, y, n, k, r, seed, clean, quiet):
    train = x[:n]
    start = time.perf_counter()
    stats = g.model.orthogonal_scores(train, k, r)
    lab, extend, prior, meta = g.cdsl.fit(train, k, r, seed, stats=stats)
    seconds = time.perf_counter() - start
    ids = meta["idx"]
    z = lab if len(x) == n else np.r_[lab, extend(x[n:])]
    parts = decomposition(train, k, r, stats, clean, quiet)
    norm = g.model.unit(train)
    smooth_stat = np.mean((np.diff(norm, n=2, axis=1) / 2) ** 2) / np.mean(norm * norm)
    row = {
        "input_sha": g.digest(x),
        "n": n,
        "nref": len(ids),
        "min_class": int(np.bincount(y[ids], minlength=k).min()),
        "min_train": int(np.bincount(y[:n], minlength=k).min()),
        "max_gap": meta["gap"],
        "smooth_ratio": smooth_stat,
        "dual_error": meta["dual_error"],
        "seconds": seconds,
        "error": sp.match(y, z, k)[0]["error"],
        "labels": sp.encode(z),
        "selected": "",
        "exact": "",
        "rank_exact": "",
        "raw_selected": "",
        "raw_exact": "",
        "raw_rank_exact": "",
        "plain_selected": "",
        "plain_exact": "",
        "plain_rank_exact": "",
        "score_attenuation": "",
    }
    if quiet is not None:
        count = int(quiet.sum())
        assert len(quiet) == n
        for name, sc in (
            ("", stats[0]),
            ("plain_", stats[1]),
            ("raw_", np.sum(x * x, axis=1)),
        ):
            which, _ = g.model.select(sc, x, k, r)
            row[name + "selected"] = len(which)
            row[name + "exact"] = int(len(which) == count and quiet[which].all())
            row[name + "rank_exact"] = int(quiet[np.argsort(sc)[:count]].all())
        row["score_attenuation"] = stats[0][quiet].mean() / stats[0][~quiet].mean()

    def variant(hat, bands):
        if np.array_equal(hat, ids) and np.array_equal(bands, prior.d):
            return row["error"]
        pred, transfer, _ = g.model.global_graph(
            train[hat] / np.sqrt(bands), k, r, seed
        )
        if n != len(x):
            assert len(hat) == n
            pred = np.r_[pred, transfer(x[n:] / np.sqrt(bands))]
        elif len(hat) < n:
            pred = g.extend(train, hat, pred, bands)
        return sp.match(y, pred, k)[0]["error"]

    for name, blocks, cap in (
        ("b4", 4, None),
        ("b16", 16, None),
        ("half", 8, k * r // 2),
        ("none", 8, 0),
    ):
        check = g.model.orthogonal_scores(train, k, r, blocks=blocks, rank_cap=cap)
        hat, bands, _, _ = g.model.parameters(train, k, r, check, "full")
        row[name] = variant(hat, bands)
        row[name + "_set"] = int(not np.array_equal(np.sort(hat), np.sort(ids)))
    # At fixed metric, compare only the ranking. At fixed ranking, vary
    # only the feature scales. The no-projection variant changes both.
    row.update(raw_rank="", ordinary="", total_scale="", none_exact="")
    if quiet is not None:
        assert smooth_stat >= 1.0
        ordinary = g.model.select(stats[1], train, k, r)[0]
        energy = g.model.select(np.sum(train * train, axis=1), train, k, r)[0]
        row["raw_rank"] = variant(energy, prior.d)
        row["ordinary"] = variant(ordinary, prior.d)
        row["total_scale"] = variant(
            ids, g.model._normalize_profile(np.mean(train * train, 0), n)
        )
        assert np.array_equal(hat, energy)
        row["none_exact"] = int(len(hat) == count and quiet[hat].all())
    pooled = g.model._normalize_profile(np.maximum(stats[2], 0), n)
    local = (np.diff(norm, n=2, axis=1) / 2) ** 2
    d = np.median(local, axis=0)
    local_profile = g.model._normalize_profile(np.r_[d[0], d, d[-1]], n)
    for name, limit in (("smooth50", 0.50), ("smooth100", 1.0)):
        row[name] = variant(ids, local_profile if smooth_stat < limit else pooled)
    return row, parts


def run(job):
    case, indices = job
    with threadpool_limits(limits=1):
        if case == "grid":
            i, j, t = indices
            seed, mats, y, quiet, _, _, clean = g.design(
                i, j, t, diagnostic_signal=True
            )
            inputs = [
                (source, seed, x, y, len(y), g.K, g.R, clean, quiet)
                for source, x in zip(g.PROFILES, mats, strict=True)
            ]
        elif case == "init":
            seed, x, y, quiet, clean = init.design(*indices, diagnostic_signal=True)
            inputs = [("isotropic", seed, x, y, len(y), g.K, g.R, clean, quiet)]
        else:
            _, seed, src, cache, _ = indices
            x, y, n, k, r, _ = sp.arrays(cache, case, seed, src)
            inputs = [(src, seed, x, y, n, k, r, None, None)]
        rows = []
        blocks = []
        for src, seed, x, y, n, k, r, clean, quiet in inputs:
            head = {"case": case, "source": src, "seed": seed}
            scores, diagnostics = capture(x, y, n, k, r, seed, clean, quiet)
            rows.append({**head, **scores})
            blocks.extend([{**head, **q} for q in diagnostics])
        return rows, blocks


def jobs(a):
    for case in sp.tasks(a.cache, None, a.smoke):
        if case[2] != "class_mean":
            yield case[0], case
    for i, j, t, _ in g.all_jobs(a.smoke, None):
        yield "grid", (i, j, t)
    for t in range(1 if a.smoke else 100):
        for i in range(10):
            yield "init", (i, t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    sp.verify_inputs(a)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        blocks = []
        for i, (r, b) in enumerate(pool.map(run, jobs(a), chunksize=3), 1):
            rows.extend(r)
            blocks.extend(b)
            if i % 100 == 0:
                print("checked", i, flush=True)
    suffix = "_demo.csv" if a.smoke else ".csv"
    assert len(rows) == (19 if a.smoke else 6110) and len(blocks) == 8 * len(rows)
    a.out.mkdir(exist_ok=True, parents=True)
    g.writecsv(a.out / ("score_checks" + suffix), rows)
    g.writecsv(a.out / ("projectors" + suffix), blocks)
    print(len(rows), "fits", len(blocks), "held-out projectors")


if __name__ == "__main__":
    main()
