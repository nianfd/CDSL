"""Reference selection, balanced affinities and the low-rank mixture in Algorithm 1."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import softmax
from sklearn.cluster import KMeans


def unit(x):
    """Normalize rows, including the zero-vector convention in the paper."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def orthogonal_scores(x, k, r, *, blocks=8, rank_cap=None):
    """Return weighted and plain scores, pooled profile, block ranks and residual.

    Each projector is learned on other rows. The two right-hand sides compute
    the constant-diagonal weights and pooled band variances in one solve.
    """
    n, p = x.shape
    normalized = unit(x)
    contrast = np.empty(n)
    plain = np.empty(n)
    pooled = np.zeros(p)
    ranks = []
    max_error = 0.0
    if blocks < 2 or (rank_cap is not None and rank_cap < 0):
        raise ValueError("At least two blocks and a nonnegative cap are required")
    cap = k * r if rank_cap is None else min(rank_cap, k * r)
    for held in np.array_split(np.arange(n), min(n, blocks)):
        other = np.delete(normalized, held, axis=0)
        q = min(cap, len(other) - 1, p - 1)
        if q:
            basis = eigh(other.T @ other, subset_by_index=(p - q, p - 1))[1][:, ::-1]
            # Column j gives the leverage for the first j+1 directions.
            leverage = np.max(np.cumsum(basis * basis, axis=1), axis=0)
            q = int((leverage < 0.5 - 1e-9).sum())
            basis = basis[:, :q]
        else:
            basis = np.empty((p, 0))
        L = np.eye(p) - basis @ basis.T
        M = L * L
        squared = (x[held] @ L) ** 2
        targets = np.column_stack((np.full(p, 1 / p), squared.sum(0)))
        answer = solve(M, targets, assume_a="pos")
        weights = answer[:, 0]
        if np.min(weights) <= 0:
            raise ArithmeticError(
                "nonpositive residual weight under the leverage bound"
            )
        max_error = max(max_error, np.max(abs(M @ weights - 1 / p)))
        contrast[held] = squared @ weights
        plain[held] = squared.sum(1) / (p - q)
        pooled += answer[:, 1]
        ranks.append(q)
    return contrast, plain, pooled / n, np.array(ranks), max_error


def select(e, x, k, r, *, cutoff=1.5):
    """Choose reference indices from the first largest admissible score ratio."""
    n = len(e)
    start, stop = k * (r + 1), int(0.6 * n)
    if stop <= start:
        return np.arange(n), 1.0
    order = np.argsort(e)
    ratios = e[order[start:stop]] / np.maximum(e[order[start - 1 : stop - 1]], 1e-30)
    pos = int(ratios.argmax())
    gap = float(ratios[pos])
    if gap < cutoff:
        return np.arange(n), gap
    subset = order[: start + pos]
    # Energy fixes the row order for the seeded graph fit, not set membership.
    return subset[np.argsort(np.sum(x[subset] * x[subset], 1))], gap


def anchors(x, k, r):
    """Raw-energy selection used by the energy ablation."""
    n = len(x)
    energy = np.sum(x * x, axis=1)
    order = np.argsort(energy)
    sorted_energy = energy[order]
    start, stop = k * (r + 1), int(0.6 * n)
    if stop <= start:
        return np.arange(n), 1.0
    gaps = sorted_energy[start:stop] / np.maximum(
        1e-30, sorted_energy[start - 1 : stop - 1]
    )
    pos = int(gaps.argmax())
    indices = order[: start + pos] if gaps[pos] >= 1.5 else np.arange(n)
    return indices, float(gaps[pos])


def _normalize_profile(profile, n):
    mean = profile.mean()
    d = profile / mean if mean > 0 else np.ones_like(profile)
    if d.std() <= 2 * np.sqrt(2 / n):
        d = np.ones_like(d)
    return (d + 0.025) / 1.025


def scale(x):
    """Estimate a local spectral proxy and test for second-order smoothness."""
    normalized = unit(x)
    local = np.diff(normalized, n=2, axis=1) / 2.0
    smooth = np.mean(local * local) < 0.75 * np.mean(normalized * normalized)
    if smooth:
        h = np.median(local * local, axis=0)
        h = np.r_[h[0], h, h[-1]]
    else:
        h = np.mean(x * x, axis=0)
    return _normalize_profile(h, len(x)), bool(smooth)


def parameters(x, k, r, stats, variant):
    """Combine the selected ranking and the corresponding band-scale rule."""
    weighted, plain, pooled, _, _ = stats
    d, smooth = scale(x)
    if variant == "energy":
        idx, gap = anchors(x, k, r)
    else:
        idx, gap = select(plain if variant == "plain" else weighted, x, k, r)
    if not smooth:
        d = _normalize_profile(np.maximum(pooled, 0), len(x))
    return idx, d, gap, smooth


def balance(h, tau):
    """Solve the graph dual, adding omitted active edges until none remain.

    The diagonal of the input affinity is overwritten. The retained potentials
    also define the graph extension for a new complete observation.
    """
    n = len(h)
    np.fill_diagonal(h, -np.inf)
    potentials = -0.5 * h.max(1)
    q = min(n - 1, 96)
    near = np.argpartition(-h, q - 1, axis=1)[:, :q]
    mask = np.zeros_like(h, dtype=bool)
    mask[np.arange(n)[:, None], near] = True
    while True:
        i, j = np.where(np.triu(mask | mask.T, 1))
        values = h[i, j]

        def objective(w, values=values, i=i, j=j):
            g = np.maximum(values + w[i] + w[j], 0)
            grad = np.bincount(i, g, minlength=n) + np.bincount(j, g, minlength=n) - tau
            return 0.5 * (g @ g) - tau * w.sum(), grad

        result = minimize(
            objective,
            potentials,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 400, "maxls": 40},
        )
        potentials = result.x
        graph = np.maximum((h + potentials[:, None] + potentials) / tau, 0)
        if not np.any((graph > 0) & (~mask) & (~mask.T)):
            break
        mask |= graph > 0
    error = float(abs(graph.sum(1) - 1).max())
    if error > 1e-4:
        raise ArithmeticError(f"graph row-sum residual {error:g} exceeds 1e-4")
    return csr_matrix(graph), potentials, error


def simplex(h, tau):
    """Project each row of h / tau onto the probability simplex."""
    sorted_rows = np.sort(h, axis=1)[:, ::-1]
    counts = np.arange(1, sorted_rows.shape[1] + 1)
    threshold = np.max((np.cumsum(sorted_rows, axis=1) - tau) / counts, axis=1)
    return np.maximum(h - threshold[:, None], 0) / tau


def graph_modes(graph, k, seed, features):
    """Leading graph modes, retaining the whole component space before iteration.

    A single Lanczos start can miss a repeated eigenvalue on disconnected
    graphs. The normalized indicators are exact modes of I - L, with
    L = diag(W @ 1) - W. This representation corrects diagonal degree errors
    from the numerical dual solve. For unit degrees I - L equals W.
    """
    n = graph.shape[0]
    count, group = connected_components(graph, directed=False)
    weights = 1.0 / np.sqrt(np.bincount(group)[group])
    C = np.zeros((n, count))
    C[np.arange(n), group] = weights
    if count == k:
        return np.ones(k), C
    if count > k:
        # Maximize the original affinity within the tied leading eigenspace.
        # The balanced graph alone has no preferred k-space in this case.
        affinity = np.abs(features @ features.T)
        compressed = C.T @ (affinity @ C)
        coeff = eigh(compressed, subset_by_index=(count - k, count - 1))[1]
        return np.ones(k), C @ coeff

    residual = 1.0 - np.asarray(graph.sum(axis=1)).ravel()

    # Unit component modes move to -2, below the rest of the spectrum.
    # No change to any eigenpair orthogonal to C.
    def mul(v):
        v = v.ravel()
        return graph @ v + residual * v - 3.0 * (C @ (C.T @ v))

    linear = LinearOperator(graph.shape, matvec=mul, dtype=float)
    initial = np.random.default_rng(seed).normal(size=n)
    values, vectors = eigsh(linear, k=k - count, which="LA", v0=initial, tol=1e-9)
    return np.r_[np.ones(count), values], np.column_stack((C, vectors))


def global_graph(z, k, r, seed, *, ridge_factor=1.0, tau_factor=1.0, diagnostics=None):
    """Partition reference rows and build the out-of-sample graph extension."""
    n, _ = z.shape
    normalized = unit(z)
    values, vectors = eigh(normalized.T @ normalized)
    # A right orthogonal rotation leaves the absolute Gram matrix unchanged.
    transform = vectors / np.sqrt(
        1 + np.maximum(values, 0) * (ridge_factor * 4 * k / n)
    )
    projected = normalized @ transform
    gamma = np.sqrt(np.sum(projected * projected) / n)
    if gamma == 0:
        raise ValueError("at least one reference spectrum must be nonzero")
    features = projected / gamma
    if diagnostics is not None:
        # Hash exactly the rows entering the Gram matrix, in reference order.
        data = np.ascontiguousarray(features, dtype="<f8")
        diagnostics["graph_input_sha256"] = hashlib.sha256(data).hexdigest()
    tau = tau_factor * max(0.5, 2 * k * r / n)
    graph, potentials, error = balance(np.abs(features @ features.T), tau)
    eigenvalues, embedding = graph_modes(graph, k, seed, features)
    clusters = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(unit(embedding))

    def extend(y):
        out = []
        for start in range(0, len(y), 512):
            rows = unit(y[start : start + 512]) @ transform / gamma
            h = np.abs(rows @ features.T) + potentials
            denom = np.where(abs(eigenvalues) < 1e-8, 1e-8, eigenvalues)
            projected_rows = simplex(h, tau) @ embedding / denom
            out.append(clusters.predict(unit(projected_rows)))
        return np.concatenate(out)

    return clusters.labels_, extend, error


@dataclass
class Prior:
    """Class moments retained after clustering.

    F[k] has shape (p, r) and gives signal covariance F[k] @ F[k].T.
    d is the mean-one diagonal profile. nu and mass contain the noise
    levels and their proportions. pi contains the class probabilities.
    """

    F: np.ndarray
    d: np.ndarray
    nu: np.ndarray
    mass: np.ndarray
    pi: np.ndarray

    def pool_classes(self):
        """Return the 'Pooled classes' model of Section 6, keeping both powers.

        Concatenating the weighted factors gives covariance sum_k pi_k F_k F_k.T
        without truncating its rank. The fitted class model stays unchanged.
        """
        factor = np.concatenate(
            [np.sqrt(w) * u for w, u in zip(self.pi, self.F, strict=True)], axis=1
        )
        return Prior(factor[None], self.d, self.nu, self.mass, np.ones(1))

    def decode(self, y, M, variant="full"):
        """Predict full signals from readings y (n, m) and sensor M (m, p).

        Here y and M denote z and P in Eqs. (39)-(40). Use 'one_power' for
        the pooled-powers comparison in Table 5 and pool_classes().decode(y, M)
        for its pooled-classes comparison. 'flat' sets the feature profile
        to one and 'both' combines 'flat' and 'one_power'. The legacy name
        'pooled' also denotes 'one_power'.
        """
        if np.iscomplexobj(y) or np.iscomplexobj(M):
            raise ValueError("Readings and sensing matrix must be real")
        y = np.asarray(y, dtype=float)
        M = np.asarray(M, dtype=float)
        if (
            M.ndim != 2
            or M.shape[1] != len(self.d)
            or not 1 <= M.shape[0] < M.shape[1]
            or y.ndim != 2
            or y.shape[0] == 0
            or y.shape[1] != M.shape[0]
            or not np.isfinite(M).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(
                "Expected finite readings (n,m) and sensor (m,p), n >= 1 and 1 <= m < p"
            )
        if np.linalg.matrix_rank(M) != M.shape[0]:
            raise ValueError("The sensing matrix must have full row rank")
        if variant not in ("full", "flat", "one_power", "pooled", "both"):
            raise ValueError("Unsupported covariance option")
        d, nu, mass = self.d, self.nu, self.mass
        if variant in ("flat", "both"):
            d = np.ones_like(d)
        if variant in ("one_power", "pooled", "both"):
            nu = np.array([nu @ mass])
            mass = np.ones(1)
        projected_noise = (M * d) @ M.T
        logs = []
        components = []
        for i, factor in enumerate(self.F):
            G = M @ factor
            for level, weight in zip(nu, mass):
                chol = cho_factor(G @ G.T + level * projected_noise, lower=True)
                solved = cho_solve(chol, y.T).T
                logs.append(
                    np.log(self.pi[i] * weight)
                    - np.log(np.diag(chol[0])).sum()
                    - 0.5 * np.sum(y * solved, axis=1)
                )
                components.append((solved @ G, factor))
        posterior = softmax(np.stack(logs, axis=1), axis=1)
        out = np.zeros((len(y), M.shape[1]))
        for j, (coeff, factor) in enumerate(components):
            out += (posterior[:, j, None] * coeff) @ factor.T
        return out


def moments(x, idx, labels, d, k, r, feedback=True):
    """Fit class factors and two noise levels from a reference partition."""
    n, p = x.shape
    scaled = x / np.sqrt(d)
    reference = scaled[idx]
    count = len(reference)
    rest = np.setdiff1d(np.arange(n), idx)
    counts = np.bincount(labels, minlength=k)
    pi = (counts + 1.0) / (count + k)
    bases = []
    spectra = []
    for i in range(k):
        rows = reference[labels == i]
        cov = rows.T @ rows / max(len(rows), 1)
        values, vectors = eigh(cov, subset_by_index=(p - r, p - 1))
        bases.append(vectors)
        spectra.append(values)
    bases = np.array(bases)

    def power(t):
        return np.stack([np.sum((t @ u) ** 2, axis=1) for u in bases], axis=1)

    floor = max(float(np.mean(reference * reference)) * 1e-8, 1e-15)
    residual = np.maximum(
        np.sum(reference * reference, axis=1)
        - power(reference)[np.arange(count), labels],
        0,
    ) / (p - r)
    if len(rest):
        low = max(residual.sum() / max(count - k * r, 1), floor)
        other = scaled[rest]
        energies = power(other)
        high = max(
            np.mean(np.sum(other * other, axis=1) - energies.max(1)) / (p - r), low
        )
        theta = max((np.sum(reference * reference) / count - p * low) / r, floor)
        rho = softmax(
            0.5 * (theta / (theta + high) / high) * energies + np.log(pi), axis=1
        )
        ratio = (low / high) * ((low + theta) / (high + theta))
        if feedback:
            # Responsibilities are fixed throughout the single basis update.
            for i in range(k):
                rows = reference[labels == i]
                S = rows.T @ rows + ratio * ((other.T * rho[:, i]) @ other)
                bases[i] = eigh(S, subset_by_index=(p - r, p - 1))[1]
        nu = np.array([low, high])
        mass = np.array([count / n, 1 - count / n])
        strength = np.full((k, r), theta)

        def assign(q):
            scores = 0.5 * (theta / (theta + high) / high) * power(q) + np.log(pi)
            return scores.argmax(1)
    else:
        # With all samples retained, classification uses the graph extension.
        groups = np.array_split(np.sort(residual), 2)
        nu = np.maximum([u.mean() for u in groups], floor)
        mass = np.array(list(map(len, groups))) / count
        strength = np.maximum(np.array(spectra) - np.dot(nu, mass), floor)
        assign = None
    factors = bases * np.sqrt(strength)[:, None, :] * np.sqrt(d)[None, :, None]
    return Prior(factors, d, nu, mass, pi), assign
