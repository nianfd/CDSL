"""Fit a reference graph and model its classes in the original coordinates."""

import numpy as np

from ._learning import (
    global_graph,
    moments,
    orthogonal_scores,
    parameters,
)


def _rows(values, name, columns=None):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty, finite 2-D array")
    if columns is not None and array.shape[1] != columns:
        raise ValueError(f"{name} must have {columns} columns")
    return array


def fit(x, k, r, seed=0, variant="full", stats=None):
    """Cluster complete, noisy observations and retain their fitted class models.

    Parameters
    ----------
    x : array-like of shape (n, p)
        Full noisy training rows in a common coordinate system.
    k : int
        Number of classes, with 2 <= k < n.
    r : int
        Common signal rank, with 1 <= r < p and p >= 3.
    seed : int
        Random seed for the graph embedding and K-means.
    variant, stats : optional
        The ranking can use the plain residual ("plain") or total signal
        energy ("energy") at fixed feature scales. stats must be the matching
        precomputed block estimate. Keep both defaults for normal use.

    Returns
    -------
    labels : ndarray of shape (n,)
        Zero-based training assignments in input order.
    classify : callable
        Assign new complete rows of shape (n_new, p) to the fitted classes.
    prior : Prior
        Fitted factors, feature scales, noise powers and mixture weights.
    info : dict
        Reference indices, block ranks, selection ratio, residual checks and
        SHA-256 of the transformed rows used in the graph.
    """
    x = _rows(x, "training spectra")
    n, p = x.shape
    if not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
        for v in (k, r)
    ):
        raise ValueError("class count and rank must be integers")
    if not (n > k >= 2 and p >= 3 and p > r >= 1):
        raise ValueError("require 2 <= k < n, p >= 3 and 1 <= r < p")
    if variant not in ("full", "plain", "energy"):
        raise ValueError("variant must be full, plain or energy")
    if stats is None:
        stats = orthogonal_scores(x, k, r)
    idx, d, gap, smooth = parameters(x, k, r, stats, variant)
    scaled = x / np.sqrt(d)
    info = {}
    reference_labels, extend, residual = global_graph(
        scaled[idx], k, r, seed, diagnostics=info
    )
    prior, assign = moments(x, idx, reference_labels, d, k, r)
    labels = np.empty(n, int)
    labels[idx] = reference_labels
    if len(idx) < n:
        rest = np.setdiff1d(np.arange(n), idx)
        labels[rest] = assign(scaled[rest])

    def classify(y):
        """Assign new complete observations in the training coordinate system."""
        y = _rows(y, "full spectra", p)
        classifier = assign if len(idx) < n else extend
        return classifier(y / np.sqrt(d))

    info = {
        **info,
        "idx": idx,
        "rank": stats[3],
        "diagonal_error": stats[4],
        "gap": gap,
        "smooth": smooth,
        "dual_error": residual,
    }
    return labels, classify, prior, info
