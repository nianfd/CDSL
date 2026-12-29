"""Audit the two fitted graphs in landscape.py before spectral rounding.

Reuse the stored feature metric and reference sets, with no refitting of CDSL
or the baselines. Only the diagnostic function reads the planted classes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


def reconstruct(x, return_features=False):
    """Compute the graph in the same eigenbasis used by the implementation."""
    n = len(x)
    normalized = g.model.unit(x)
    values, vectors = eigh(normalized.T @ normalized)
    transform = vectors / np.sqrt(1 + np.maximum(values, 0) * (4 * g.K / n))
    projected = normalized @ transform
    features = projected / np.sqrt(np.sum(projected * projected) / n)
    tau = max(0.5, 2 * g.K * g.R / n)
    result = g.model.balance(np.abs(features @ features.T), tau)
    if return_features:
        return (*result, features)
    return result


def row_residual(z, label):
    """Frobenius norm after centering unit embedding rows within fitted groups."""
    rows = g.model.unit(z)
    _, ids, counts = np.unique(label, return_inverse=True, return_counts=True)
    centers = np.zeros((len(counts), z.shape[1]))
    np.add.at(centers, ids, rows)
    centers /= counts[:, None]
    return np.linalg.norm(rows - centers[ids])


def rounding_check(z, label, sizes, lower):
    """Certify the fitted labels for a reference set with all classes present.

    lower is a lower bound on 1 minus the sum of squared principal sines
    between the embedding and class indicator spaces, clipped below at zero.
    Class sizes and the lower bound use ground truth for evaluation only.
    """
    assert 0 <= lower <= 1 and len(sizes) == z.shape[1] and min(sizes) > 0
    assert len(z) == len(label) == sum(sizes)
    assert len(np.unique(label)) <= len(sizes)
    scatter = row_residual(z, label)
    penalty = np.sqrt(2 * np.sqrt(len(z) * max(sizes)) * (1 - np.sqrt(lower)))
    limit = np.sqrt(2 * min(sizes) / (min(sizes) + 1))
    return {
        "scatter": float(scatter),
        "upper": float(scatter + penalty),
        "limit": float(limit),
        "certified": int(scatter + penalty < limit - 1e-8),
    }


def diagnostic(w, truth, prediction, embedding=None):
    """Class-balanced edge mass and the two-class Rayleigh comparison."""
    a = w.toarray()
    assert np.allclose(a, a.T, rtol=0, atol=1e-12)
    assert a.min() >= 0 and not np.any(a.diagonal())
    n = len(a)
    group = truth.astype(float)
    s = group - group.mean()
    s /= np.linalg.norm(s)
    count = np.bincount(truth)
    assert len(count) == 2 and count.min() > 0
    cross = float(
        a[truth == 0][:, truth == 1].sum() * (1 / count[0] + 1 / count[1]) / 2
    )
    lap = np.diag(a.sum(1)) - a
    assert abs(s @ lap @ s - 2 * cross) < 1e-10
    val, v = eigh(lap, subset_by_index=(0, 2))
    gap = val[2] - val[1]
    if embedding is None:
        embedding = v[:, :2]
    else:
        assert np.allclose(embedding.T @ embedding, np.eye(2), atol=1e-6)
        # Independent eigenvalue check even for a multiple top eigenvalue.
        np.testing.assert_allclose(
            np.linalg.eigvalsh(embedding.T @ lap @ embedding), val[:2], atol=1.0e-6
        )
    align = float(np.sum((embedding.T @ s) ** 2))
    cert = max(0.0, min(1.0, (val[2] - 2 * cross) / gap)) if gap > 1e-8 else 0.0
    assert cert <= align + 1e-6
    result = rounding_check(embedding, prediction, count, cert)
    frac = float(np.mean(truth != prediction))
    assert not result["certified"] or frac in (0.0, 1.0)
    return {
        "nodes": n,
        "first": int(count[0]),
        "cross": cross,
        "second": val[1],
        "third": val[2],
        "alignment": align,
        "lower": cert,
        "error": 100 * min(frac, 1 - frac),
        **result,
    }


def audit(item):
    row, col, trial, work = item
    seed, mat, y, *_ = g.design(row, col, trial)
    records = []
    with threadpool_limits(limits=1):
        for i, x in enumerate(mat):
            key = g.tag(seed, i)
            raw = np.fromfile(work / (key + "_raw.bin"), dtype="<f8").reshape(x.shape)
            np.testing.assert_array_equal(raw, x)
            with np.load(work / (key + ".npz")) as f:
                idx = f["idx"]
                scaled = x / np.sqrt(f["profile"])
                summary = {}
                for name, ids in (("CDSL", idx), ("all_graph", np.arange(len(x)))):
                    if name == "CDSL" or len(idx) != len(x):
                        w, _, error, features = reconstruct(scaled[ids], True)
                        _, embedding = g.model.graph_modes(w, 2, seed, features)
                        if name == "CDSL":
                            assert abs(float(f["dual"]) - error) < 1e-8
                        summary = diagnostic(w, y[ids], f[name][ids], embedding)
                    else:
                        np.testing.assert_array_equal(f["CDSL"], f[name])
                    records.append(
                        dict(
                            seed=seed,
                            profile=g.PROFILES[i],
                            ratio=g.RATIOS[row],
                            count=g.COUNTS[col],
                            input_sha=g.digest(x),
                            method=name,
                            **summary,
                        )
                    )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    records = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, data in enumerate(
            pool.map(audit, g.all_jobs(False, a.work), chunksize=2), 1
        ):
            records.extend(data)
            if i % 100 == 0:
                print("graph audit", i, flush=True)
    assert len(records) == 10000
    a.out.mkdir(exist_ok=True, parents=True)
    g.writecsv(a.out / "edges.csv", records)


if __name__ == "__main__":
    main()
