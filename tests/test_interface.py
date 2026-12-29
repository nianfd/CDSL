"""From the rows in Eq. (8) to the two controls in Table 5."""

import sys
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import landscape
import preprocess

from cdsl import fit


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))
        self.rng = np.random.default_rng(591)

    def test_transformed_rows_match_the_matrix_actually_clustered(self):
        seed, arrays, *_ = landscape.design(1, 0, 0)
        for x in arrays:
            _, _, prior, info = fit(x, k=2, r=3, seed=seed)
            ref = (x / np.sqrt(prior.d))[info["idx"]]
            n = len(ref)
            self.assertEqual(n, 12)
            b1 = preprocess.features(ref, n, 2)
            self.assertEqual(info["graph_input_sha256"], landscape.digest(b1))
            # Evaluate B0.T @ J**2 @ B0 from Eq. (8) without using eigenvectors.
            b0 = (ref / np.linalg.norm(ref, axis=1, keepdims=True)).T
            a = np.eye(x.shape[1]) + (8 / n) * b0 @ b0.T
            gram = b0.T @ np.linalg.solve(a, b0)
            gram /= np.trace(gram) / n
            np.testing.assert_allclose(b1 @ b1.T, gram, atol=1e-12)

    def test_no_test_rows_enter_the_training_transform(self):
        train = self.rng.normal(size=(61, 23))
        _, _, prior, info = fit(train, 2, 2, seed=21)
        self.assertEqual(len(info["idx"]), len(train))
        extra = self.rng.normal(size=(17, 23)) * 1e3
        x = np.vstack([train, extra]) / np.sqrt(prior.d)
        b1 = preprocess.features(x, len(train), 2)
        self.assertEqual(landscape.digest(b1[: len(train)]), info["graph_input_sha256"])

    def test_distinct_pooling_controls(self):
        x = self.rng.normal(size=(64, 23))
        x[16:] *= 7
        _, _, prior, _ = fit(x, 2, 2, seed=5)
        pooled = prior.pool_classes()
        expected = sum(w * f @ f.T for w, f in zip(prior.pi, prior.F, strict=True))
        np.testing.assert_allclose(pooled.F[0] @ pooled.F[0].T, expected, atol=1e-12)
        np.testing.assert_array_equal(pooled.nu, prior.nu)
        np.testing.assert_array_equal(pooled.mass, prior.mass)
        self.assertEqual(len(pooled.F), 1)
        self.assertEqual(len(prior.F), 2)
        z = self.rng.normal(size=(7, 5))
        p = np.eye(23)[:5]
        np.testing.assert_array_equal(
            prior.decode(z, p, variant="one_power"),
            prior.decode(z, p, variant="pooled"),
        )

    def test_invalid_readings_and_dependent_rows(self):
        _, _, prior, _ = fit(self.rng.normal(size=(20, 9)), 2, 2)
        p = np.eye(9)[:3]
        z = self.rng.normal(size=(2, 3))
        for readings, sensor in [
            (z + 1j, p),
            (z, p + 1j),
            (z, p[[0, 1, 1]]),
            (z[:0], p),
            (z, p[:, :-1]),
            (z, np.zeros_like(p)),
            (np.ones((2, 9)), np.eye(9)),
        ]:
            with self.assertRaises(ValueError):
                prior.decode(readings, sensor)


if __name__ == "__main__":
    unittest.main()
