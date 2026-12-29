"""Independent checks of the compressed prediction rule and design."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "tools")]
import compression as cr
import grouped
import landscape as g
from check_prediction import latent_mean

from cdsl._learning import Prior


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))
        r = np.random.default_rng(401)
        self.rng = r
        d = np.geomspace(0.25, 4, 9)
        self.prior = Prior(
            r.standard_normal((2, 9, 3)),
            d / d.mean(),
            np.array([0.08, 2.7]),
            np.array([0.25, 0.75]),
            np.array([0.6, 0.4]),
        )

    def test_hidden_class_covariance(self):
        # Equal observed covariances still allow different hidden correlations.
        base = self.prior
        F = base.F.copy()
        F[1, :4] = -F[0, :4]
        pr = Prior(F, base.d, base.nu, base.mass, base.pi)
        P = np.eye(9)[:4]
        sig = F @ F.transpose(0, 2, 1)
        self.assertGreater(np.linalg.norm(sig[0] - sig[1]), 1.0)
        np.testing.assert_allclose(P @ sig[0] @ P.T, P @ sig[1] @ P.T)
        z = self.rng.normal(size=(40, 4))
        np.testing.assert_allclose(
            pr.decode(z, P), cr.merge_classes(pr).decode(z, P), rtol=1e-11, atol=1e-11
        )

    def test_visible_class_covariance(self):
        # Test the large-reading limit for a dense, nonorthogonal sensor,
        # both unequal and tied noise powers, and nonuniform class weights.
        base = self.prior
        P = self.rng.normal(size=(3, 9))
        N = P @ np.diag(base.d) @ P.T
        S = (P @ base.F) @ (P @ base.F).transpose(0, 2, 1)
        for noise in (base.nu, np.repeat(base.nu.max(), 2)):
            pr = Prior(base.F, base.d, noise, base.mass, base.pi)
            avg = cr.merge_classes(pr)
            top = S + noise.max() * N
            inv = np.linalg.inv(top)
            mean_inv = np.linalg.inv(np.einsum("k,kij->ij", base.pi, top))
            eig, vec = np.linalg.eigh(mean_inv - inv)
            k = eig[:, -1].argmax()
            v = vec[k, :, -1]
            expected = noise.max() * (v @ mean_inv @ v - min(v @ A @ v for A in inv))
            self.assertGreater(expected, 1e-7)
            z = 10000.0 * v[None, :]
            diff = (pr.decode(z, P) - avg.decode(z, P))[0]
            scaled = v @ np.linalg.solve(N, P @ diff) / 10000.0
            self.assertAlmostEqual(scaled, expected, places=10)

    def test_exact_conditioning_by_dense_joint_gaussian(self):
        pr = self.prior
        for P in (np.eye(9)[[0, 2, 4, 6]], self.rng.standard_normal((4, 9))):
            readings = self.rng.normal(size=(6, 4))
            logs = []
            means = []
            for k, factor in enumerate(pr.F):
                S = factor @ factor.T
                for j, power in enumerate(pr.nu):
                    V = P @ (S + power * np.diag(pr.d)) @ P.T
                    solve = np.linalg.solve(V, readings.T)
                    logs.append(
                        np.log(pr.pi[k] * pr.mass[j])
                        - 0.5
                        * (np.linalg.slogdet(V)[1] + np.sum(readings.T * solve, 0))
                    )
                    means.append((S @ P.T @ solve).T)
            mean = np.einsum("kt,ktd->td", softmax(logs, axis=0), means)
            hard = np.stack(means)[np.argmax(logs, axis=0), np.arange(len(readings))]
            np.testing.assert_allclose(
                pr.decode(readings, P), mean, rtol=1.0e-11, atol=1.0e-11
            )
            np.testing.assert_allclose(
                cr.winner(pr, readings, P), hard, rtol=1.0e-11, atol=1.0e-11
            )
            svd_mean, svd_hard = latent_mean(pr, readings, P, include_hard=True)
            np.testing.assert_allclose(svd_mean, mean, rtol=1.0e-11, atol=1.0e-11)
            np.testing.assert_allclose(svd_hard, hard, rtol=1.0e-11, atol=1.0e-11)
            C = self.rng.normal(size=(4, 4)) + 5 * np.eye(4)
            np.testing.assert_allclose(
                pr.decode(readings @ C.T, C @ P), mean, rtol=1.0e-11, atol=1.0e-11
            )

    def test_moment_matching_and_collapse(self):
        pr = self.prior
        one = cr.merge_classes(pr)
        np.testing.assert_allclose(
            one.F[0] @ one.F[0].T,
            np.einsum("k,kir,kjr->ij", pr.pi, pr.F, pr.F),
            atol=1.0e-13,
        )
        identical = Prior(np.repeat(pr.F[0:1], 2, axis=0), pr.d, pr.nu, pr.mass, pr.pi)
        P = self.rng.standard_normal((5, 9))
        obs = self.rng.normal(size=(10, 5))
        np.testing.assert_allclose(
            identical.decode(obs, P),
            cr.merge_classes(identical).decode(obs, P),
            atol=1.0e-11,
        )
        pooled = Prior(pr.F, pr.d, np.array([pr.nu @ pr.mass]), np.ones(1), pr.pi)
        np.testing.assert_allclose(
            pr.decode(obs, P, variant="pooled"), pooled.decode(obs, P)
        )

    def test_sensor_nesting_new_rows_and_separate_errors(self):
        s, mats, _, _, shape, bases, train = g.design(3, 1, 17, diagnostic_signal=True)
        tests = [
            cr.fresh(s, bases, d, g.RATIOS[3], int(g.COUNTS[1]))
            for d in (np.ones(g.D), shape)
        ]
        np.testing.assert_array_equal(tests[0][0], tests[1][0])
        target = tests[0][0]
        np.testing.assert_allclose(
            (tests[0][1] - target) * np.sqrt(shape), tests[1][1] - target, atol=1.0e-12
        )
        self.assertFalse(np.array_equal(target, train))
        self.assertFalse(np.array_equal(tests[0][1], mats[0]))
        seen = {}
        for name, P in cr.sensors(s):
            np.testing.assert_allclose(P @ P.T, np.eye(len(P)), atol=1.0e-12)
            if name in seen:
                np.testing.assert_array_equal(P[: len(seen[name])], seen[name])
            seen[name] = P
            pred = np.zeros_like(target)
            mse, unseen = cr.losses(target, pred, P)
            known = np.mean(np.sum((target @ P.T) ** 2, 1))
            self.assertAlmostEqual(
                g.D * mse, known + (g.D - len(P)) * unseen, places=10
            )
        self.assertEqual(set(seen), {"dense", "bands"})

    def test_heppcat_single_power_has_ppca_solution(self):
        y = self.rng.normal(size=(110, 14))
        y[:, :3] *= 3.0
        model, history, converged = grouped.heppcat(
            y, np.zeros(len(y), int), 3, np.ones(14)
        )
        self.assertTrue(converged)
        self.assertTrue(np.all(np.diff(history) >= -1.0e-10))
        w, v = np.linalg.eigh(y.T @ y / len(y))
        noise = w[:-3].mean()
        F = v[:, -3:] * np.sqrt(w[-3:] - noise)
        np.testing.assert_allclose(model.nu, noise, rtol=1.0e-10)
        np.testing.assert_allclose(model.F[0] @ model.F[0].T, F @ F.T, atol=1.0e-10)

    def test_block_sensitivity_and_empty_span(self):
        y = self.rng.normal(size=(40, 18))
        sc = g.model.orthogonal_scores(y, 2, 3, blocks=4, rank_cap=0)
        np.testing.assert_allclose(sc[0], np.mean(y * y, axis=1))
        np.testing.assert_allclose(sc[1], np.mean(y * y, axis=1))
        np.testing.assert_allclose(sc[2], np.mean(y * y, axis=0))
        np.testing.assert_array_equal(sc[3], np.zeros(4))
        for bad in ({"blocks": 1}, {"rank_cap": -1}):
            with self.assertRaises(ValueError):
                g.model.orthogonal_scores(y, 2, 3, **bad)


if __name__ == "__main__":
    unittest.main()
