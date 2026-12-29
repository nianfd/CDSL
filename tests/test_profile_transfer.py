"""Numerical checks of the equal-leverage calculation and fixed label mapping."""

import unittest

import numpy as np
from scipy.special import ndtr

from tools.paired_evidence import lookup


class FeatureMixing(unittest.TestCase):
    def test_equal_scores_and_different_projection_risks(self):
        """Use full matrices for the scores and both class projections."""
        for p0 in (3, 4, 8, 12, 32):
            with self.subTest(width=p0):
                d = np.tile(np.geomspace(0.25, 4, p0), 2)
                d /= d.mean()
                p = 2 * p0
                basis = np.kron(np.eye(2), np.ones((p0, 1)) / np.sqrt(p0))
                R = np.eye(p) - basis @ basis.T
                H = R**2
                np.testing.assert_allclose(
                    np.linalg.solve(H, np.ones(p) / p), np.ones(p) / (p - 2), atol=1e-13
                )
                raw = H @ d
                corr = np.linalg.solve(H, raw)
                np.testing.assert_allclose(corr, d, atol=1e-13)
                np.testing.assert_allclose(
                    raw / raw.mean(), ((p0 - 2) * d + 1) / (p0 - 1), atol=1e-13
                )
                risks = []
                for profile, offset in [
                    (raw, (1 + 0.025 * (p0 - 1)) / (p0 - 2)),
                    (corr, 0.025),
                ]:
                    metric = (profile / profile.mean() + 0.025) / 1.025
                    np.testing.assert_allclose(metric, (d + offset) / (1 + offset))
                    scaled = basis / np.sqrt(metric[:, None])
                    axes = scaled / np.linalg.norm(scaled, axis=0)
                    # Conditional signal coefficient and sample power both one.
                    covariance = axes.T @ np.diag(d / metric) @ axes
                    var = covariance[0, 0]
                    np.testing.assert_allclose(covariance, np.eye(2) * var)
                    shift = (axes.T @ scaled[:, 0])[0] / np.sqrt(var)
                    m1, m2, m3 = [np.mean((d + offset) ** (-j)) for j in (1, 2, 3)]
                    g = m1**2 / (m1 - offset * m2)
                    gradient = (
                        2 * offset * m1 * (m2**2 - m1 * m3) / (m1 - offset * m2) ** 2
                    )
                    self.assertAlmostEqual(shift**2, g, places=12)
                    self.assertLess(gradient, 0)

                    def ratio(c, d=d):
                        w = 1 / (d + c)
                        return w.mean() ** 2 / np.mean(d * w * w)

                    step = 1e-6
                    self.assertAlmostEqual(
                        gradient,
                        (ratio(offset + step) - ratio(offset - step)) / (2 * step),
                        places=7,
                    )
                    # The sum and difference of the two projected readings are
                    # independent normals. Opposite signs mean misassignment.
                    q = ndtr(shift / np.sqrt(2))
                    risks.append(2 * q * (1 - q))
                self.assertLess(risks[1], risks[0])

    def test_fixed_matching(self):
        """A held-out class reversal must remain an error even at 100% CE."""
        y = np.array([0, 1, 0, 1, 0, 1])
        perm, inverse = lookup(y, 1 - y, 2)
        np.testing.assert_array_equal(perm, [1, 0])
        np.testing.assert_array_equal(inverse[1 - y], y)
        self.assertTrue((inverse[y] != y).all())


if __name__ == "__main__":
    unittest.main()
