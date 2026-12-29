"""Closed-form checks for the score radius and the error-count implication."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from reference_checks import distortion, stability, witness

from cdsl import _learning as model


class SelectionTests(unittest.TestCase):
    def test_radius_and_change_at_the_boundary(self):
        rng = np.random.default_rng(701)
        for n in (12, 15, 16, 24, 60, 101):
            x = rng.normal(size=(n, 20))
            # No admissible cut, a single candidate, equal maxima, steep
            # competitors on either side and exactly the activation value.
            tests = [
                np.ones(n),
                np.power(2.0, np.arange(n) % 5),
                np.geomspace(1.0, 10.0, n),
            ]
            if n >= 24:
                for a, b in [
                    (1.0, 5.0),
                    (1.5, 1.0),
                    (2.0, 2.0),
                    (2.0, 3.0),
                    (6.0, 6.1),
                    (9.0, 4.0),
                ]:
                    tests.append(
                        np.r_[np.ones(8), np.full(3, a), np.full(n - 11, a * b)]
                    )
            for _ in range(50):
                v = rng.lognormal(size=n)
                v[rng.integers(n) :] *= rng.choice([1, 3, 10, 100])
                tests.append(v)
            for scores in tests:
                scores = rng.permutation(scores)
                ind = model.select(scores, x, 2, 3)[0]
                length, rad, j, _ = stability(scores)
                self.assertEqual(len(ind), length)
                if j is None:
                    self.assertTrue(np.isinf(rad))
                    continue
                self.assertGreaterEqual(rad, 1)
                for _ in range(12):
                    mult = rng.uniform(1, rad, size=n)
                    candidate = model.select(scores * mult, x, 2, 3)[0]
                    np.testing.assert_array_equal(ind, candidate)
                if rad > 1:
                    # The bound must also hold for perturbations that reorder
                    # individual rows, not just piecewise-constant changes.
                    mult = rng.permutation(np.geomspace(1, 1 + 0.999 * (rad - 1), n))
                    np.testing.assert_array_equal(
                        ind, model.select(scores * mult, x, 2, 3)[0]
                    )
                snew = witness(scores)
                self.assertLessEqual(distortion(scores, snew), rad * (1 + 2e-6))
                self.assertNotEqual(len(model.select(snew, x, 2, 3)[0]), length)

    def test_residual_to_hungarian_count(self):
        # All 2x2 contingency tables with counts at most 9 and all 3x3
        # tables with counts at most 2. Include ties, empty returned groups,
        # imbalanced true classes and repeated row maxima.
        for k, max_count in [(2, 9), (3, 2)]:
            seen = 0
            tight = 0
            for flat in itertools.product(range(max_count + 1), repeat=k * k):
                matrix = np.asarray(flat, dtype=float).reshape(k, k)
                small = matrix.sum(axis=1).min()
                if small == 0:
                    continue
                fitting = matrix.sum(axis=0)
                cost = (
                    matrix.sum()
                    - ((matrix * matrix).sum(axis=0) / np.maximum(1, fitting)).sum()
                )
                if cost >= small - 1e-11:
                    continue
                matching = linear_sum_assignment(-matrix)
                h = matrix.sum() - matrix[matching].sum()
                bound = small * cost / (2 * small - cost)
                self.assertLessEqual(h, bound + 1.0e-10)
                seen += 1
                tight += int(h > 0 and abs(bound - h) < 1.0e-11)
            self.assertGreater(seen, 0)
            self.assertGreater(tight, 0)

    def test_predicted_labels_unchanged_for_fixed_metric(self):
        from cdsl import fit

        rng = np.random.default_rng(517)
        for mult in (1, 10):
            a = rng.standard_normal((24, 100))
            a[12:] *= mult
            stats = model.orthogonal_scores(a, 2, 3)
            _, rad, _, _ = stability(stats[0])
            perturb = rng.uniform(1, 1 + 0.99 * (rad - 1), len(a))
            changed = (stats[0] * perturb, *stats[1:])
            first = fit(a, 2, 3, 21, stats=stats)
            second = fit(a, 2, 3, 21, stats=changed)
            np.testing.assert_array_equal(first[3]["idx"], second[3]["idx"])
            np.testing.assert_array_equal(first[0], second[0])
            for key in ("F", "d", "pi", "nu", "mass"):
                np.testing.assert_allclose(
                    getattr(first[2], key), getattr(second[2], key), atol=1e-12
                )

    def test_unsplit_prior_and_posterior(self):
        """Independent SVD and direct Gaussian conditioning when every row enters."""
        from scipy.special import softmax
        from scipy.stats import multivariate_normal

        rng = np.random.default_rng(359)
        for n in (18, 19):
            p, k, r = 13, 2, 3
            labels = np.arange(n) % k
            scales = np.geomspace(0.25, 4.0, p)
            scales /= scales.mean()
            x = rng.normal(size=(n, p))
            x[:, :5] *= 4
            prior, assign = model.moments(x, np.arange(n), labels, scales, k, r)
            self.assertIsNone(assign)
            strengths = []
            directions = []
            energies = []
            t = x / np.sqrt(scales)
            for j in range(k):
                y = t[labels == j]
                _, sv, vt = np.linalg.svd(y, full_matrices=False)
                u = vt[:r].T
                directions.append(u)
                strengths.append(sv[:r] ** 2 / len(y))
                residual = y - y @ u @ u.T
                energies.extend(np.sum(residual**2, axis=1) / (p - r))
            energies = sorted(energies)
            mid = (n + 1) // 2
            floor = max(1.0e-15, 1.0e-8 * np.mean(t**2))
            powers = np.maximum(
                [np.mean(energies[:mid]), np.mean(energies[mid:])], floor
            )
            masses = np.array([mid, n - mid]) / n
            pi = (1 + np.bincount(labels)) / (n + k)
            np.testing.assert_allclose(prior.nu, powers)
            np.testing.assert_allclose(prior.mass, masses)
            np.testing.assert_allclose(prior.pi, pi)
            P = rng.normal(size=(5, p))
            z = rng.normal(size=(4, 5))
            means = []
            logits = []
            for j in range(k):
                basis = np.sqrt(scales)[:, None] * directions[j]
                covariance = (
                    basis * np.maximum(strengths[j] - powers @ masses, floor)
                ) @ basis.T
                np.testing.assert_allclose(
                    covariance, prior.F[j] @ prior.F[j].T, rtol=1.0e-10, atol=1.0e-12
                )
                for w, power in zip(masses, powers, strict=True):
                    cov_z = P @ (covariance + power * np.diag(scales)) @ P.T
                    means.append(z @ np.linalg.solve(cov_z, P @ covariance))
                    logits.append(
                        np.log(w * pi[j]) + multivariate_normal.logpdf(z, cov=cov_z)
                    )
            direct = np.einsum("ab,abc->bc", softmax(logits, axis=0), means)
            np.testing.assert_allclose(
                prior.decode(z, P), direct, atol=2.0e-11, rtol=2.0e-11
            )


if __name__ == "__main__":
    unittest.main()
