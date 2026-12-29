"""Read-only comparison with public ALPCAHUS result tensors.

This is optional. The historical tensors are never used in model fitting.
The public check is at the level of aggregate errors and PCA oracle counts.
Only the two reruns in results/released.csv use verified identical input bytes.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from fetch import HISTORY, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--oracle-only",
        type=Path,
        help="Use the separate author_design.jl diagnostic CSV instead of reruns",
    )
    a = p.parse_args()
    if not __debug__:
        raise ValueError("Enable Python assertions")
    verify(a.cache, HISTORY, True)
    folder = a.cache / "history"
    if a.oracle_only:
        data = pd.read_csv(a.oracle_only)
    else:
        data = pd.read_csv(a.results / "released.csv")
        data = data[data.method == "CDSL"].rename(
            columns={"row": "i", "col": "j", "trial": "t"}
        )
    for key, source, reps, col in (
        ("grid", "ekss", 50, 5),
        ("count", "goodpts", 25, 6),
    ):
        with h5py.File(folder / source / "trialData.jld", "r") as file:
            historical = file["alpcah"][()]
            oracle = file["oracle"][()]
        assert oracle.shape == historical.shape == (reps, col, 5)
        print(
            f"{key} archived ALPCAHUS CE, {reps} repeats/cell: {historical.mean():.6f}%"
        )
        print(
            f"{key} mean for unequal sample powers: {historical[:, :, 1:].mean():.6f}%"
        )
        print(historical.mean(0).T.round(3))
        for dim, f in data[data["case"] == key].groupby("dimension"):
            assert len(f) == reps * col * 5
            val = oracle[f.t.values - 1, f.j.values - 1, f.i.values - 1]
            counts = val * 2 * (f.n1 + f.n2) / 100
            np.testing.assert_allclose(counts, np.rint(counts), atol=1e-7)
            match = (np.rint(counts) == f.oracle_wrong).sum()
            print(f"{key} p={dim}: {match}/{len(f)} equal oracle counts")
    with h5py.File(folder / "astronomy_spectra" / "trialData1.jld", "r") as h:
        errors = h["test_errors"][()]
        assert errors.shape == (100, 1, 8)
        print(
            f"Quasar archive: {len(errors)} entries, ALPCAHUS CE {errors[:, 0, 2].mean():.6f}%"
        )
    print("Use paired, regenerated inputs for method differences.")


if __name__ == "__main__":
    main()
