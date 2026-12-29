"""Small deterministic checks of the learned graph and its label diagnostic."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from edge_diagnostic import diagnostic, reconstruct, rounding_check, row_residual

from cdsl import _learning as model


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))

    def test_disconnected_components_with_unequal_counts(self):
        y = np.repeat([0, 1], [4, 7])
        w = np.equal.outer(y, y).astype(float)
        np.fill_diagonal(w, 0)
        w /= w.sum(1, keepdims=True)
        out = diagnostic(csr_matrix(w), y, 1 - y)
        self.assertAlmostEqual(out["cross"], 0)
        self.assertAlmostEqual(out["alignment"], 1)
        self.assertAlmostEqual(out["lower"], 1)
        self.assertAlmostEqual(out["error"], 0)

    def test_known_component_modes_and_ties(self):
        # Disjoint 3-, 4- and 5-cliques give an exactly triple leading mode.
        groups = np.repeat(np.arange(3), [3, 4, 5])
        n = len(groups)
        a = np.equal.outer(groups, groups).astype(float)
        np.fill_diagonal(a, 0)
        a /= a.sum(1, keepdims=True)
        a[1, 2] += 1.0e-8
        a[2, 1] += 1.0e-8
        w = csr_matrix(a)
        fixed = a + np.diag(1 - a.sum(1))
        val = np.linalg.eigvalsh(fixed)
        features = np.random.default_rng(982).normal(size=(n, 5))
        base = np.eye(3)[groups] / np.sqrt(np.bincount(groups)[groups, None])
        for k in (2, 3, 4, 6):
            lam, z = model.graph_modes(w, k, 7, features)
            np.testing.assert_allclose(z.T @ z, np.eye(k), atol=2.0e-8)
            np.testing.assert_allclose(np.sort(lam), val[-k:], atol=2.0e-8)
            np.testing.assert_allclose(fixed @ z, z * lam, atol=2.0e-8)
            if k == 3:
                np.testing.assert_allclose(z @ z.T, base @ base.T, atol=2.0e-8)
            elif k == 2:
                q = np.abs(features @ features.T)
                opt = np.linalg.eigvalsh(base.T @ q @ base)[-k:].sum()
                self.assertAlmostEqual(np.trace(z.T @ q @ z), opt, places=10)

    def test_repeated_eigenvalue_regression(self):
        import landscape as g

        # The class labels are withheld until after both fits.
        seed, arrays, truth, *_ = g.design(0, 0, 1)
        for x in arrays:
            labels, _, prior, info = g.cdsl.fit(x, 2, 3, seed)
            self.assertEqual(len(info["idx"]), len(x))
            w, _, _, features = reconstruct(x / np.sqrt(prior.d), True)
            lam, z = model.graph_modes(w, 2, seed, features)
            np.testing.assert_array_equal(lam, np.ones(2))
            np.testing.assert_allclose(
                model.unit(z) @ model.unit(z).T, np.equal.outer(truth, truth), atol=1e-8
            )
            np.testing.assert_array_equal(
                np.equal.outer(labels, labels), np.equal.outer(truth, truth)
            )

    def test_cut_and_eigenvalue_bound(self):
        rng = np.random.default_rng(2026)
        sizes = [9, 8]
        y = np.repeat([0, 1], sizes)
        k = len(y)
        c = rng.normal(size=(k, k))
        w, _, _ = model.balance((c + c.T) / 30 + np.equal.outer(y, y) * 0.35, 2.0)
        scores = diagnostic(w, y, y)
        self.assertLessEqual(scores["lower"], scores["alignment"] + 1e-8)
        cross = float(w[: sizes[0], sizes[0] :].sum())
        self.assertAlmostEqual(scores["cross"], cross * np.mean(1 / np.array(sizes)))
        self.assertGreater(scores["lower"], 0.5)

    def test_rounding_certificate_all_partitions(self):
        from itertools import product

        # Unequal class sizes. Enumerate all 3^7 assignments, including ties,
        # empty clusters and splits that exchange an entire small class.
        y = np.repeat(np.arange(3), [2, 2, 3])
        count = np.bincount(y)
        ideal = np.eye(3)[y] / np.sqrt(count[y, None])
        cutoff = np.sqrt(2 * min(count) / (1 + min(count)))
        total = 0
        minimum = np.inf
        for assignment in product(range(3), repeat=len(y)):
            pred = np.array(assignment)
            valid = np.array_equal(np.equal.outer(pred, pred), np.equal.outer(y, y))
            score = rounding_check(ideal, pred, count, 1.0)
            self.assertEqual(score["certified"], int(valid))
            if valid:
                total += 1
            else:
                minimum = min(minimum, score["upper"])
        self.assertEqual(total, 6)
        self.assertAlmostEqual(minimum, cutoff, places=12)

    def test_rounding_bound_on_random_graphs(self):
        from scipy.linalg import eigh

        rng = np.random.default_rng(321)
        ncert = 0
        for k in (2, 3, 5):
            count = np.arange(3, 3 + k)
            y = np.repeat(np.arange(k), count)
            ideal = np.eye(k)[y] / np.sqrt(count[y, None])
            for level in (1e-6, 0.06, 0.2, 1.0, 10.0):
                cross = rng.uniform(0, level, (len(y), len(y)))
                a = np.equal.outer(y, y).astype(float) + (cross + cross.T) / 2
                np.fill_diagonal(a, 0)
                lap = np.diag(a.sum(axis=1)) - a
                values, vec = eigh(lap)
                z = vec[:, :k]
                measure = np.trace(ideal.T @ lap @ ideal)
                ratio = (measure - values[:k].sum()) / (values[k] - values[k - 1])
                self.assertLessEqual(
                    k - np.linalg.norm(z.T @ ideal) ** 2, ratio + 1e-10
                )
                low = np.clip(1 - ratio, 0, 1)
                for pred in (y, rng.permutation(y), y.copy()):
                    if pred is not y and np.array_equal(pred, y):
                        pred[0] = 1
                    c = rounding_check(z, pred, count, low)
                    self.assertLessEqual(row_residual(ideal, pred), c["upper"] + 1e-8)
                    if c["certified"]:
                        ncert += 1
                        np.testing.assert_array_equal(
                            np.equal.outer(pred, pred), np.equal.outer(y, y)
                        )
        self.assertGreaterEqual(ncert, 3)

    def test_sign_invariant_cost_and_shift(self):
        rng = np.random.default_rng(104)
        x = rng.normal(size=(35, 12))
        w, _, _ = reconstruct(x)
        signs = rng.choice([-1, 1], size=(len(x), 1))
        w2, _, _ = reconstruct(x * signs)
        np.testing.assert_allclose(w.toarray(), w2.toarray(), atol=2e-7)
        # A row + column cost shift is constant over the degree constraints.
        sq = (x * x).sum(1)
        a = np.abs(x @ x.T)
        d = 0.5 * (sq[:, None] + sq[None, :]) - a
        v = w.toarray()
        target = len(x) * sq.mean()
        self.assertAlmostEqual(np.sum((a + d) * v), target, delta=1e-4)
        gap = np.minimum(
            ((x[:, None] - x[None, :]) ** 2).sum(2),
            ((x[:, None] + x[None, :]) ** 2).sum(2),
        )
        np.testing.assert_allclose(gap, 2 * d, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
