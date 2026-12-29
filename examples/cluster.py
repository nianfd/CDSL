"""A single paired benchmark realization. No external data or Julia needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import numpy as np
from landscape import PROFILES, binary_errors, design
from threadpoolctl import threadpool_limits

import cdsl


def main():
    seed, inputs, truth, quiet, _, _ = design(1, 0, 0)
    with threadpool_limits(limits=1):
        for name, x in zip(PROFILES, inputs, strict=True):
            labels, assign, prior, info = cdsl.fit(x, k=2, r=3, seed=seed)
            # These bases span the learned subspaces in the input coordinates.
            bases = [np.linalg.qr(factor, mode="reduced")[0] for factor in prior.F]
            for basis, factor in zip(bases, prior.F, strict=True):
                np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
                np.testing.assert_allclose(
                    basis @ (basis.T @ factor), factor, atol=1e-12
                )
            # Truth is read only to evaluate labels after the fit.
            scores = binary_errors(truth, labels, quiet)
            refs = info["idx"]
            print(
                f"{name:>10s} | {len(refs)} of {len(x)} references | "
                f"gap {info['gap']:.3f} | error {scores['error']:.2f}% | "
                f"{len(bases)} bases of shape {bases[0].shape} | "
                f"degree residual {info['dual_error']:.2g}"
            )
            assert np.isclose(np.mean(prior.d), 1)
            assert labels.shape == (len(x),)
            remaining = np.setdiff1d(np.arange(len(x)), refs)
            if len(remaining) > 0:
                np.testing.assert_array_equal(assign(x[remaining]), labels[remaining])


if __name__ == "__main__":
    main()
