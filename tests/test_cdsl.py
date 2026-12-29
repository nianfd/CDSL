"""Small, offline checks of each mathematical step and both prediction paths."""

import unittest

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from cdsl import _learning as core
from cdsl import fit


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))
        self.rng = np.random.default_rng(24)

    def test_residual_mixing_and_two_summaries(self):
        x = self.rng.normal(size=(72, 64)) * np.linspace(0.8, 1.2, 64)
        score, plain, profile, ranks, error = core.orthogonal_scores(x, 2, 2)
        estimates = np.zeros_like(x)
        self.assertLess(error, 1e-12)
        for block, q in zip(np.array_split(np.arange(len(x)), 8), ranks, strict=True):
            a = np.delete(core.unit(x), block, 0)
            u = eigh(a.T @ a, subset_by_index=(60, 63))[1][:, ::-1][:, :q]
            R = np.eye(64) - u @ u.T
            H = R * R
            var = np.exp(self.rng.standard_normal(64))
            mixed = R @ np.diag(var) @ R
            np.testing.assert_allclose(H @ var, np.diag(mixed), atol=2e-12)
            w = np.linalg.solve(H, np.ones(64) / 64)
            self.assertGreater(w.min(), 0)
            h = 1 - np.diag(R)
            self.assertLess(w.max(), 4 / len(h))
            margin = (1 - h.max()) * (1 - 2 * h.max())
            self.assertAlmostEqual(margin, np.min(2 * H.diagonal() - H.sum(1)))
            signal = R @ self.rng.standard_normal(64)
            leakage = np.linalg.solve(H, signal**2)
            self.assertLessEqual(abs(leakage).max(), max(abs(signal)) ** 2 / margin)
            self.assertLessEqual(w @ (signal**2), 4 * (signal @ signal) / len(h))
            np.testing.assert_allclose(
                w - 1 / (64 - q), np.linalg.solve(H, h - q / 64) / (64 - q), atol=2e-13
            )
            metric = R @ np.diag(w) @ R
            np.testing.assert_allclose(np.diag(metric), np.full(64, 1 / 64), atol=1e-13)
            estimates[block] = np.linalg.solve(H, (R @ x[block].T) ** 2).T
            np.testing.assert_allclose(
                plain[block], np.linalg.norm(x[block] @ R, axis=1) ** 2 / (64 - q)
            )
        np.testing.assert_allclose(estimates.mean(0), profile)
        np.testing.assert_allclose(estimates.mean(1), score)

    def test_ranking_boundary_and_scaling(self):
        x = self.rng.standard_normal((40, 30))
        scores = np.r_[np.ones(12), 1.5 * np.ones(28)]
        ids, gap = core.select(scores, x, 2, 3)
        self.assertEqual(gap, 1.5)
        np.testing.assert_array_equal(np.sort(ids), np.arange(12))
        ids, _ = core.select(scores, x, 2, 3, cutoff=1.51)
        self.assertEqual(len(ids), len(x))
        for j in (7, 24, 39):
            scores = np.r_[np.ones(j), 2 * np.ones(40 - j)]
            ids, _ = core.select(scores, x, 2, 3)
            self.assertEqual(len(ids), 40)
        d = core._normalize_profile(np.r_[np.zeros(19), 1], 1000)
        self.assertAlmostEqual(d.mean(), 1)
        self.assertAlmostEqual(d.min(), 1 / 41)
        smooth = np.arange(1, 31, dtype=float)[None, :] * np.arange(1, 5)[:, None]
        self.assertTrue(core.scale(smooth)[1])

    def test_optimality_conditions(self):
        n = 133
        u = core.unit(self.rng.standard_normal((n, 19)))
        q = np.abs(u @ u.T)
        tau = 0.78
        g, alpha, err = core.balance(q.copy(), tau)
        W = g.toarray()
        self.assertLess(err, 1e-4)
        np.testing.assert_allclose(W, W.T, atol=1e-13)
        np.testing.assert_allclose(W.sum(1), np.ones(n), atol=1e-4)
        np.testing.assert_allclose(W.diagonal(), 0)
        opt = (q + alpha[:, None] + alpha) / tau
        np.fill_diagonal(opt, 0)
        np.testing.assert_allclose(W, np.maximum(opt, 0), atol=1e-12)
        v = core.simplex(q[:9] + alpha, tau)
        self.assertTrue(np.all(v >= 0))
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-12)

    def test_one_weighted_update(self):
        x = self.rng.normal(size=(44, 26))
        x[16:] *= 5
        idx = np.arange(16)
        labels = np.arange(16) % 2
        d = np.linspace(0.8, 1.2, 26)
        start, _ = core.moments(x, idx, labels, d, 2, 2, feedback=False)
        fitted, predict = core.moments(x, idx, labels, d, 2, 2)
        z = x / np.sqrt(d)
        bases = start.F / np.sqrt(d)[None, :, None]
        theta = np.sum(bases[0] ** 2) / 2
        U = bases / np.sqrt(theta)
        chi = theta / (2 * start.nu * (start.nu + theta))
        other = z[len(idx) :]
        rho = softmax(
            np.stack([np.linalg.norm(other @ b, axis=1) ** 2 for b in U], 1) * chi[1]
            + np.log(start.pi),
            axis=1,
        )
        energies = []
        for c in range(2):
            weight = np.r_[chi[0] * (labels == c), chi[1] * rho[:, c]]
            V = np.linalg.eigh((z.T * weight) @ z)[1][:, -2:]
            B = fitted.F[c] / np.sqrt(theta * d)[:, None]
            np.testing.assert_allclose(B @ B.T, V @ V.T, atol=1e-9)
            energies.append(np.linalg.norm(other @ V, axis=1) ** 2)
        expected = (np.log(start.pi) + chi[1] * np.array(energies).T).argmax(1)
        np.testing.assert_array_equal(predict(other), expected)

    def test_both_prediction_paths(self):
        for split in (False, True):
            x = self.rng.normal(size=(70, 50))
            if split:
                x[14:] *= 10
            labels, fn, prior, info = fit(x, 2, 2, 6)
            self.assertEqual(len(info["idx"]), 14 if split else len(x))
            self.assertEqual(labels.shape, (70,))
            z = self.rng.normal(size=(17, 50))
            self.assertTrue(np.isin(fn(z), [0, 1]).all())
            readings = np.eye(50)[::3]
            self.assertEqual(prior.decode(z @ readings.T, readings).shape, z.shape)
            self.assertAlmostEqual(prior.pi.sum(), 1)
            self.assertAlmostEqual(prior.mass.sum(), 1)
            self.assertAlmostEqual(prior.d.mean(), 1)
            np.testing.assert_array_equal(labels, fit(x, 2, 2, 6)[0])
            self.assertLess(info["dual_error"], 1e-4)

    def test_reject_invalid_data(self):
        x = self.rng.standard_normal((7, 9))
        for a, k, r in [
            (x, 1, 1),
            (x, 2, 9),
            (x, 7, 2),
            (x, 2.5, 2),
            (x[:, 0], 2, 1),
            (np.full_like(x, np.nan), 2, 1),
            (x + 1j, 2, 1),
        ]:
            with self.assertRaises(ValueError):
                fit(a, k, r)
        with self.assertRaises(ValueError):
            fit(x, 2, 1, variant="unknown")
        _, fn, _, _ = fit(x, 2, 2)
        with self.assertRaises(ValueError):
            fn(x[:, :-1])


if __name__ == "__main__":
    unittest.main()
