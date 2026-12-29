"""Algebraic checks for Sections 4.2 to 4.4 using fixed matrices only."""

import unittest
from fractions import Fraction as F

import numpy as np
from numpy.testing import assert_allclose


class ReferenceGraph(unittest.TestCase):
    def test_two_forms_of_the_transformed_gram_matrix(self):
        """Equation (25) includes the effect of refitting the transform."""
        a = np.array([[1.0, 0.0, 0.6], [0.0, 1.0, 0.8]])
        b = np.array([[1.0, 0.0, 0.8], [0.0, 1.0, 0.6]])
        c = 8 / a.shape[1]

        def matrices(x):
            g = x.T @ x
            inv = np.linalg.inv(np.eye(x.shape[1]) + c * g)
            fit = x.T @ np.linalg.solve(np.eye(x.shape[0]) + c * x @ x.T, x)
            assert_allclose(fit, g @ inv, atol=1e-12)
            return g, inv, fit

        g, inv, fit = matrices(a)
        h, alt, other = matrices(b)
        assert_allclose(fit - other, inv @ (g - h) @ alt, atol=1e-12)
        self.assertLessEqual(np.linalg.norm(fit - other), np.linalg.norm(g - h))

    def test_class_totals_with_nonuniform_edges(self):
        """The class space can lead even when every node has cross-class edges."""
        inner = 0.4 * (np.ones((3, 3)) - np.eye(3))
        outer = 0.1 * np.eye(3) + np.ones((3, 3)) / 30
        w = np.block([[inner, outer], [outer, inner]])
        f = np.kron(np.eye(2), np.ones((3, 1))) / np.sqrt(3)
        assert_allclose(w.sum(axis=1), 1)
        self.assertTrue(np.all(outer > 0))
        self.assertGreater(np.ptp(outer), 0)
        assert_allclose(w @ f, f @ (f.T @ w @ f))
        values, vectors = np.linalg.eigh(w)
        assert_allclose(values[-2:], [0.6, 1.0])
        self.assertGreater(values[-2], values[-3])
        assert_allclose(vectors[:, -2:] @ vectors[:, -2:].T, f @ f.T, atol=1e-14)

    def test_two_level_gap_before_and_after_clipping(self):
        """A constant positive contrast works on both sides of saturation."""
        m, k, tau = 3, 2, F(1, 2)
        n = k * m
        for within, across in [(F(2, 5), F(3, 10)), (F(4, 5), F(1, 4))]:
            contrast = within**2 - across**2
            gap = min(contrast / (within + across), tau / (m - 1))
            out = (tau - (m - 1) * gap) / (n - 1)
            inside = out + gap
            shift = inside - within
            self.assertEqual(max(0, across + shift), out)
            self.assertEqual((m - 1) * inside + (n - m) * out, tau)
            self.assertEqual((m - 1) * inside - m * out + inside, m * gap)


class VarianceCorrection(unittest.TestCase):
    def test_profile_risk_decomposition(self):
        """Equation (34) before clipping and unit-mean normalization."""
        for direction in [np.ones(6), np.array([1, 1, 1, 1, 1, 2])]:
            p = len(direction)
            r = np.eye(p) - np.outer(direction, direction) / (direction @ direction)
            h = r**2
            m = h / (1 - 1 / p)
            d = np.arange(1.0, p + 1) / ((p + 1) / 2)
            inv = np.linalg.inv(h)
            v = 2 * inv @ ((r @ np.diag(d) @ r) ** 2) @ inv
            neff = (1 + 2 + 4) ** 2 / (1 + 4 + 16)
            raw = np.linalg.norm(m @ d - d) ** 2 + np.trace(m @ v @ m.T) / neff
            corrected = np.trace(v) / neff
            bias = (np.eye(p) - m) @ d
            cost = np.trace((np.eye(p) - m @ m) @ v) / neff
            self.assertAlmostEqual(raw - corrected, bias @ bias - cost)

    def test_signal_threshold_and_spectral_margin(self):
        """Exact rational identities in Theorem 4 and Appendix C."""
        rho, offset = F(1, 4), F(1, 40)
        for width in [4, 8, 12]:
            multiplier = F(width - 1, width - 2)
            base = 2 + offset
            ordinary = 1 - 2 * rho**2 / base
            corrected = 1 - 2 * multiplier * rho**2 / base
            self.assertEqual(ordinary - corrected, 2 * rho**2 / ((width - 2) * base))
            power = (ordinary + corrected) / 2
            for mu in [F(1), multiplier]:
                plus, minus = base + 2 * mu * rho, base - 2 * mu * rho
                signal = power * (1 / plus + 1 / minus) / 2
                interference = ((1 + rho) / plus + (1 - rho) / minus) / 2
                self.assertEqual(signal, power * base / (plus * minus))
                self.assertEqual(interference, (base - 2 * mu * rho**2) / (plus * minus))
                self.assertEqual(signal > interference, mu == multiplier)
                self.assertLess(9 * offset * base / (plus * minus), F(1, 7))
                energy = [power / offset, signal, interference]
                transformed = [v / (sum(energy) + 8 * v) for v in energy]
                z = [v / sum(transformed) for v in transformed]
                same_class, same_sign, both = [abs(1 - 2 * v) for v in z[::-1]]
                self.assertEqual(same_class > same_sign, mu == multiplier)
                self.assertLess(both, min(same_class, same_sign))
                self.assertGreater(max(same_class, same_sign), F(3, 4))


if __name__ == "__main__":
    unittest.main()
