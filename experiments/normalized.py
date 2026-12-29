"""Verify that the quasar comparisons survive unit-length graph inputs.

This uses the same spectra and seeds as spectra.py. In addition to the released
settings, apply the two normalized-input graph implementations used for the
simulations. TSC retains its quasar neighborhood of 20. For A-DSSC report both
the spectrum and simulation penalties, keeping the second penalty at 0.1.
"""

import argparse
from pathlib import Path

import landscape
import spectra as sp
from field_checks import outcomes
from threadpoolctl import threadpool_limits


def run(a):
    sp.verify_inputs(a)
    scores, parts = [], []
    for case, seed, source, cache, _ in sp.tasks(a.cache, None, False):
        if case != "qso":
            continue
        x, y, n, k, _, _ = sp.arrays(cache, case, seed, source)
        sha = sp.digest(x)
        for name, z in (
            ("TSC_spherical", landscape.tsc(x, k, seed, q=20)),
            ("ADSSC_spherical", sp.adssc.predict(x, k, seed)),
            ("ADSSC_unit", sp.adssc.predict(x, k, seed, eta1=1000.0)),
        ):
            stats, labels = outcomes(case, source, seed, n, k, y, z, sha, name)
            scores.extend(stats)
            parts.append(labels)
        if len(parts) % 60 == 0:
            print("Checked", len(parts), "unit-length partitions", flush=True)
    assert len(parts) == 300
    a.out.mkdir(exist_ok=True, parents=True)
    sp.writecsv(a.out / "normalized.csv", scores)
    sp.writecsv(a.out / "normalized_labels.csv", parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(p.parse_args())
