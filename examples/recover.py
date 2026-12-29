"""Fit one set of classes, then change the sensor without retraining."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import compression
import landscape as grid
import numpy as np
from threadpoolctl import threadpool_limits

import cdsl


def main():
    with threadpool_limits(limits=1):
        row, col, t = 1, 1, 0
        seed, x, _, _, d, bases = grid.design(row, col, t)
        _, _, prior, info = cdsl.fit(x[1], k=2, r=3, seed=seed)
        # Draw new rows only after fitting. Test labels and noise levels
        # are never supplied to the predictor.
        clean, test = compression.fresh(
            seed, bases, d, grid.RATIOS[row], int(grid.COUNTS[col])
        )
        print(
            f"Fitted {len(info['idx'])} references to {len(x[1])} noisy training rows"
        )
        for name, P in compression.sensors(seed):
            readings = test @ P.T
            prediction = prior.decode(readings, P)
            mse = np.mean((prediction - clean) ** 2)
            print(f"{name:>6s} | {len(P):2d} readings | test MSE {mse:.5f}")
            assert prediction.shape == test.shape
            assert np.isfinite(mse)


if __name__ == "__main__":
    main()
