"""A-DSSC, fixed-parameter CPU reimplementation for the ALPCAHUS comparison.

Lim, Vidal & Haeffele, Doubly Stochastic Subspace Clustering.
https://arxiv.org/abs/2011.14859
Original Julia solver and grid (the authors vary eta1 and eta2):
https://github.com/cptq/SubspaceClusteringJulia/blob/314aba7da1c4ec1022b81ed744af8191dd8d2136/rep_solver.jl
https://github.com/cptq/SubspaceClusteringJulia/blob/314aba7da1c4ec1022b81ed744af8191dd8d2136/main.jl
ALPCAHUS comparison, including the synthetic trial used to fix parameters:
https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/adssc/trials.ipynb
https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/adssc.jl
https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/cluster.jl

The A in A-DSSC denotes the approximate/sequential method. This implements
the eta3=0 (no L1) branch only. The reference ALPCAHUS synthetic trial uses
unit-length observations and (eta1, eta2)=(50, 0.1). These are the defaults here. For QSO we use the released
params1.jld values (1000, 0.1) and the original input magnitudes. They are not universal defaults or fitted on this task.
Numerical differences from Julia: samples in rows, Cholesky linear solves,
SciPy L-BFGS-B without bounds, symmetric reduction of the random-walk
eigenproblem, and one seeded sklearn Elkan k-means++ run. Optimizer stopping,
eigenvectors in tied eigenspaces and random draws may differ.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ETA1 = 50.0
ETA2 = 0.1


def _affinity(x, *, eta1=ETA1, standardize=True):
    """Return the symmetric affinity and the pre-symmetrization feasibility error."""
    n = len(x)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("A-DSSC requires finite, nonzero observation vectors")
    z = x / norm if standardize else x
    # Diagonal-constrained ridge self-expression. C[:, j] predicts point j.
    eye = np.eye(n)
    inv = cho_solve(cho_factor(z @ z.T + eta1 * eye), eye)
    affinity = np.abs(inv / np.diag(inv)[None, :])
    np.fill_diagonal(affinity, 0)

    # Quadratic optimal transport over nonnegative doubly stochastic matrices.
    # Keep both potentials; |C| need not be symmetric. The zero diagonal is a
    # constraint on C only, not on the projected matrix.
    def transport(v):
        return np.maximum(affinity + v[:n, None] + v[None, n:], 0.0) / ETA2

    def dual(v):
        a = transport(v)
        cost = 0.5 * ETA2 * np.sum(a * a) - v.sum()
        grad = np.concatenate((a.sum(axis=1), a.sum(axis=0))) - 1.0
        return cost, grad

    init = np.full(2 * n, -0.5 * affinity.max())
    res = minimize(
        dual,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 1000, "maxls": 50},
    )
    point = res.x.copy()
    error = float(np.max(np.abs(dual(point)[1])))
    if error > 1e-5:
        # The objective can round off before the marginal tolerance is met.
        # Refine the same dual with its active-set Hessian. The small damping
        # removes the shift indeterminacy of the two dual potentials only.
        from scipy.sparse import bmat, csr_matrix, diags
        from scipy.sparse.linalg import spsolve

        for _ in range(60):
            grad = dual(point)[1]
            mask = csr_matrix((transport(point) > 0).astype(float))
            dl = np.asarray(mask.sum(1)).ravel() + 1e-8
            dr = np.asarray(mask.sum(0)).ravel() + 1e-8
            hess = bmat([[diags(dl), mask], [mask.T, diags(dr)]], format="csc")
            step = spsolve(hess, -ETA2 * grad)
            for j in range(24):
                test = point + step * (0.5**j)
                if np.linalg.norm(dual(test)[1]) < np.linalg.norm(grad):
                    point = test
                    break
            else:
                break
            error = float(np.max(np.abs(dual(point)[1])))
            if error < 1e-8:
                break
    a = transport(point)
    if not np.isfinite(error) or error > 1e-5:
        raise RuntimeError(f"A-DSSC marginal residual {error:g} ({res.message})")
    return (a + a.T) * 0.5, error


def predict(x, k, seed, *, eta1=ETA1, standardize=True):
    """Cluster n samples in rows using a known k. Return 0-based integer labels."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not isinstance(k, (int, np.integer)) or not 1 <= k <= len(x):
        raise ValueError("Expected a 2-D matrix and an integer 1 <= k <= n")
    if k == 1 or k == len(x):
        return np.zeros(len(x), dtype=int) if k == 1 else np.arange(k)
    with threadpool_limits(limits=1):
        a, _ = _affinity(x, eta1=eta1, standardize=standardize)
        # Right eigenvectors of I - D^{-1} A from its symmetric similar
        # matrix. Include the trivial eigenvector, normalize columns only.
        d = a.sum(axis=1) ** (-0.5)
        lap = np.eye(len(x)) - d[:, None] * a * d[None, :]
        _, u = eigh(lap, subset_by_index=(0, k - 1))
        emb = d[:, None] * u
        emb /= np.linalg.norm(emb, axis=0)
        return KMeans(
            n_clusters=int(k),
            init="k-means++",
            n_init=1,
            random_state=int(seed),
            algorithm="elkan",
        ).fit_predict(emb)
