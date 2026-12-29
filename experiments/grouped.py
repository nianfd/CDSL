"""Independent implementation of grouped HePPCAT in scaled coordinates.

Alternating EM updates from Hong et al., IEEE Transactions on Signal
Processing (2021). Training group assignments are estimated by CDSL and
the test-time variance group is unknown. Use the same conditioning code
as for CDSL, with a single factor of rank K*r.
"""

import numpy as np
from scipy.linalg import eigh

from cdsl._learning import Prior

MAX_ITER = 20000
TOL = 1.0e-6


def expectation(x, F, v):
    """Single component after subtracting its mean, with variance v for each row."""
    lam, U = np.linalg.eigh(F.T @ F)
    lam = np.maximum(lam, 0.0)
    projected = x @ (F @ U)
    inv = 1.0 / (lam + v[:, None])
    zrot = projected * inv
    z = zrot @ U.T
    cov = inv * v[:, None]
    norm2 = np.einsum("ij,ij->i", x, x)
    quadratic = np.maximum(norm2 - np.sum(zrot * projected, axis=1), 0.0) / v
    logdet = (x.shape[1] - F.shape[1]) * np.log(v) - np.sum(np.log(inv), axis=1)
    ll = -0.5 * (quadratic + logdet + x.shape[1] * np.log(2.0 * np.pi))
    # E[||x - F h||^2 | x, component] including latent posterior variance.
    resid = x - z @ F.T
    sq = np.einsum("ij,ij->i", resid, resid) + cov @ lam
    return ll, sq, (z, cov, U)


def factor_step(x, weight, moments):
    z, cov, U = moments
    h = (z.T * weight) @ z + (U * (weight @ cov)) @ U.T
    return np.linalg.solve(h, (z.T * weight) @ x).T


def group_average(values, group):
    return np.bincount(group, weights=values) / np.bincount(group)


def stopped(new, old):
    if not np.isfinite(new) or new - old < -1.0e-8 * (1 + abs(old)):
        raise ArithmeticError(("nonmonotone likelihood", old, new))
    return new - old <= TOL * (1 + abs(old))


def heppcat(raw, group, rank, d):
    """Single zero-mean subspace. Alternate the factor and variance EM steps."""
    y = raw / np.sqrt(d)
    n, p = y.shape
    floor = 1.0e-6 * np.mean(y * y)
    S = y.T @ y / n
    e, U = eigh(S, subset_by_index=(p - rank, p - 1), check_finite=False)
    noise = max((np.trace(S) - e.sum()) / (p - rank), floor)
    F = U * np.sqrt(np.maximum(e - noise, 0.0))
    weights = np.bincount(group) / n
    levels = np.full(len(weights), noise)
    history = []
    for it in range(MAX_ITER + 1):
        v = levels[group]
        ll, _, mom = expectation(y, F, v)
        history.append(ll.mean())
        done = it > 0 and stopped(history[-1], history[-2])
        if done or it == MAX_ITER:
            break
        F = factor_step(y, 1.0 / v, mom)
        # Recondition on the updated F before the second EM step.
        _, sq, _ = expectation(y, F, v)
        levels = np.maximum(group_average(sq, group) / p, floor)
    model = Prior((F * np.sqrt(d)[:, None])[None], d, levels, weights, np.ones(1))
    return model, np.array(history), done
