"""Numerical identities for the theory and evaluation code, without data downloads."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import betaln, eval_legendre, ndtr
from scipy.stats import poisson
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from contrasts import beta, values
from landscape import COUNTS, D, R, design, model
from spectra import decode, encode, match


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))
        self.rng = np.random.default_rng(773)

    def test_noncentral_chi_square(self):
        # Independent numerical check via Gauss-Legendre over the coefficient
        # cube and the discrete Poisson law, instead of the Laplace integral.
        a, b = np.polynomial.legendre.leggauss(8)
        energies = 100 * np.sum(np.array(np.meshgrid(a, a, a)) ** 2, axis=0).ravel()
        weights = np.prod(np.array(np.meshgrid(b, b, b)), axis=0).ravel() / 8
        points = np.arange(200)
        for noise in [7.575, 15.05, 30]:
            expected = (
                poisson.pmf(points[:, None], energies[None, :] / (2 * noise)) @ weights
            )
            direct = expected @ (2 * points / (D + 2 * points)) / R
            self.assertAlmostEqual(direct, beta(noise), places=9)

    def test_unequal_feature_variances(self):
        # A nonsymmetric signal law after band scaling. Condition on each
        # support point and compute the exact first directional moment of uu'.
        p = 4
        s = np.array([[1.0, 3.0, 0, 0], [2.5, -1.0, 0, 0], [0.0, 1.0, 0, 0]])
        w = np.array([0.20, 0.25, 0.55])
        xi = (s.T * w) @ s
        constant = (xi - np.trace(xi) * np.eye(p) / p) / (p + 2)
        lengths = np.sum(s**2, axis=1)
        j = np.arange(40)
        errors = []
        for noise in (1000, 2000, 4000):
            prob = poisson.pmf(j[None, :], lengths[:, None] / (2 * noise))
            amp = prob @ (2 * j / (p + 2 * j))
            a = (s.T * (w * amp / lengths)) @ s
            centered = a - np.trace(a) * np.eye(p) / p
            errors.append(np.linalg.norm(noise * centered - constant))
        np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 2, rtol=0.002)
        self.assertLess(errors[-1], 0.001 * np.linalg.norm(constant))

    def test_absolute_kernel(self):
        # The zeroth and second angular moments determine the leading term.
        def check_coefficient(p):
            b = (p - 1) / 2
            norm = 2 * np.exp(-betaln(0.5, b))

            def avg(f):
                return (
                    norm
                    * quad(lambda t: f(t) * (1 - t * t) ** (b - 1), 0, 1, epsabs=1e-14)[
                        0
                    ]
                )

            lam = p * (p + 2) * avg(lambda t: t) / (2 * (p + 1))
            self.assertAlmostEqual(
                avg(lambda t: (t - lam * t * t) * (p * t * t - 1)), 0.0, places=12
            )

        for p in (3, 4, 50, 100, 181, 200):
            check_coefficient(p)

        # Axisymmetric densities on the two-sphere with a rank-one Gaussian
        # signal. Direct Legendre quadrature for equal and orthogonal axes.
        # Uniform direction has first absolute moment 1/2 in dimension 3.
        t, weights = np.polynomial.legendre.leggauss(96)
        t, weights = (1 + t) / 2, weights / 2
        degree = np.arange(2, 34, 2)
        polynomials = eval_legendre(degree[:, None], t)
        pair = (2 * degree + 1) * (1 - eval_legendre(degree, 0))
        absolute = pair * (polynomials @ (t * weights))
        square = pair * (polynomials @ (t * t * weights))
        lam = 15 / 16
        remainders = []
        for power in (16.0, 32.0, 64.0, 128.0):
            density = (1 + 1 / power) ** (-0.5) * (1 - t * t / (power + 1)) ** (-1.5)
            self.assertAlmostEqual(density @ weights, 1.0, places=13)
            modes = polynomials @ (density * weights)
            a, b = absolute @ (modes * modes), square @ (modes * modes)
            projected = (3 * (density @ (t * t * weights)) - 1) / 2
            self.assertAlmostEqual(b, projected**2, places=14)
            remainders.append(abs(a - lam * b))
        # Doubling both powers should reduce the remainder by a factor of 16.
        factors = np.array(remainders[:-1]) / np.array(remainders[1:])
        self.assertTrue(np.all((factors > 13) & (factors < 17)))
        self.assertLess(abs(factors[-1] - 16), 0.6)

    def test_distinct_pairs(self):
        _, xx, y, group, _, basis = design(1, 0, 0)
        empirical = values(xx[0], y, group, np.ones(D), basis)
        u = model.unit(xx[0])
        squared = (u @ u.T) ** 2
        for k, src, tgt in (
            ("aa", group, group),
            ("ab", group, ~group),
            ("bb", ~group, ~group),
        ):
            use = src[:, None] & tgt[None, :] & ~np.eye(len(y), dtype=bool)
            equal = y[:, None] == y[None, :]
            direct = squared[use & equal].mean() - squared[use & ~equal].mean()
            self.assertAlmostEqual(direct, empirical[k], places=13)

    def test_ordering_bound(self):
        pwr = np.array([0.1, 0.2, 2.0, 10.0, 40.0, 85.0])
        bs = np.array([beta(v) for v in pwr])
        for _ in range(50):
            ratio = np.exp(self.rng.normal(size=len(bs)) * 1.8)
            s = pwr * ratio
            order = s.argsort()
            kappa = ratio.max() / ratio.min()
            for count in range(2, len(bs)):
                gap = s[order[count]] / s[order[count - 1]]
                bound = min(1.0, gap / kappa) ** 2
                selected = np.sort(pwr[order[:count]])
                self.assertTrue(np.all(selected >= pwr[:count]))
                limit = max(1.0, kappa / gap) * pwr[:count]
                self.assertTrue(np.all(selected <= limit + 1.0e-10))

                def pair(w):
                    return w.sum() ** 2 - w @ w

                actual = pair(bs[order[:count]]) / pair(bs[:count])
                self.assertLessEqual(bound, actual + 1e-12)
                self.assertLessEqual(actual, 1 + 1e-12)
                if gap > kappa:
                    np.testing.assert_array_equal(
                        sorted(order[:count]), np.arange(count)
                    )

    def test_noise_order_for_balanced_graphs(self):
        # Exact small comparison with quantized observations and no fitted
        # parameters. Every balanced four-node graph without self-links is
        # a mixture of the three perfect matchings. With a random balanced
        # binary assignment, each matching costs either zero or one.
        rows = np.array(list(itertools.product([-1, 1], repeat=4)))
        labels = rows[rows.sum(axis=1) == 0]
        correct = (labels[:, 1:] == labels[:, :1]).astype(float)
        np.testing.assert_array_equal(correct.sum(1), np.ones(6))

        def risk(v):
            # The sign of a N(+/-1, v_i) observation flips with probability e_i.
            e = ndtr(-1 / np.sqrt(v))
            equal = rows[:, None, :] == labels[None, :, :]
            joint = np.prod(np.where(equal, 1 - e, e), axis=2) / len(labels)
            self.assertAlmostEqual(joint.sum(), 1.0)
            weighted_cost = joint @ (1 - correct)
            return weighted_cost.min(axis=1).sum()

        self.assertLess(risk(np.full(4, 0.01)), 1e-8)
        self.assertAlmostEqual(risk(np.full(4, 1e14)), 2.0 / 3.0, places=11)
        for _ in range(30):
            powers = np.sort(np.exp(self.rng.normal(size=8)))
            scale = np.exp(self.rng.normal(size=8) * 1.2)
            scores = powers * scale
            order = np.argsort(scores)
            chosen = np.sort(powers[order[:4]])
            gap = scores[order[4]] / scores[order[3]]
            ratio = max(1.0, scale.max() / scale.min() / gap)
            self.assertLessEqual(risk(powers[:4]), risk(chosen) + 1.0e-12)
            self.assertLessEqual(risk(chosen), risk(ratio * powers[:4]) + 1.0e-12)

    def test_minimax_variance_on_residual_space(self):
        p = 23
        basis = np.linalg.qr(self.rng.normal(size=(p, 2)))[0]
        R = np.eye(p) - basis @ basis.T
        H = R * R
        self.assertGreater(np.diag(R).min(), 0.5)
        w = self.rng.standard_normal(p)

        def minimum(diagonal):
            return R @ np.diag(np.linalg.solve(H, diagonal)) @ R

        A = minimum(w)
        np.testing.assert_allclose(np.diag(A), w)
        norm2 = w @ np.linalg.solve(H, w)
        self.assertAlmostEqual(np.sum(A * A), norm2, places=11)
        for _ in range(20):
            # Perturb the solution within the same residual and diagonal constraints.
            x = self.rng.standard_normal((p, p))
            B = R @ ((x + x.T) * 0.5) @ R
            variation = B - minimum(np.diag(B))
            alternative = A + variation
            np.testing.assert_allclose(np.diag(alternative), w, atol=1e-12)
            self.assertAlmostEqual(np.sum(A * variation), 0, places=11)
            self.assertGreater(np.sum(alternative**2), norm2)
            cap = 3.0
            v = cap * self.rng.random(p)
            covariance = R @ np.diag(v) @ R
            self.assertLessEqual(
                np.trace(A @ covariance @ A @ covariance), cap**2 * norm2
            )
            self.assertAlmostEqual(
                np.trace(A @ (cap * R) @ A @ (cap * R)), cap**2 * norm2, places=10
            )

    def test_pair_information(self):
        for k in (2, 3, 7):
            P = self.rng.dirichlet(np.ones(11), k)
            Q = self.rng.dirichlet(np.ones(13), k)
            same = P.T @ Q / k
            diff = (np.outer(P.sum(0), Q.sum(0)) - P.T @ Q) / (k * (k - 1))
            exact = np.maximum(same - diff, 0).sum()
            terms = []
            for i in range(k):
                for j in range(i):
                    terms.append(
                        np.abs(P[i] - P[j]).sum() * np.abs(Q[i] - Q[j]).sum() / 4
                    )
            self.assertLessEqual(exact, np.mean(terms) + 1e-14)
            if k == 2:
                self.assertAlmostEqual(exact, np.mean(terms), places=14)

    def test_matching_and_grid(self):
        np.testing.assert_array_equal(COUNTS, [6, 80, 153, 226, 300])
        y = np.tile(np.arange(16), 5)
        z = self.rng.permutation(16)[y]
        np.testing.assert_array_equal(decode(encode(z)), z)
        stats, align = match(y, z, 16)
        self.assertEqual(stats["ari"], 1)
        self.assertEqual(stats["error"], 0)
        altered, _unused = match(y, (z + 1) % 16, 16, align)
        self.assertEqual(altered["error"], 100)
        self.assertEqual(altered["ari"], 1)


if __name__ == "__main__":
    unittest.main()
