"""Evaluate the ordering inequality on the stored trials, without a new fit.

Planted powers are supplied to the diagnostic only. The population contrast
calculations concern the isotropic signal model in Theorem 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import landscape as g
import numpy as np
from contrasts import beta
from threadpoolctl import threadpool_limits


def summary(i, j, t, work):
    seed, obs, _y, quiet, _d, _b = g.design(i, j, t)
    variance = np.where(quiet, 0.1, 0.1 * g.RATIOS[i])
    rows = []
    for p, x in enumerate(obs):
        key = g.tag(seed, p)
        with np.load(work / (key + ".npz")) as f:
            scores = f["weighted"]
            idx = f["idx"]
            gap = float(f["gap"])
        raw = np.fromfile(work / (key + "_raw.bin"), dtype="<f8").reshape(x.shape)
        np.testing.assert_array_equal(raw, x)
        ids, val = g.model.select(scores, x, g.K, g.R)
        np.testing.assert_array_equal(ids, idx)
        assert gap == val and scores.min() > 0
        spread = scores / variance
        kappa = float(spread.max() / spread.min())
        split = len(idx) < len(x)
        exact = split and len(idx) == quiet.sum() and quiet[idx].all()
        if split and gap > kappa:
            assert variance[idx].max() < np.delete(variance, idx).min()
        meta = {
            "seed": seed,
            "profile": g.PROFILES[p],
            "input_sha": g.digest(x),
            "ratio": g.RATIOS[i],
            "count": int(g.COUNTS[j]),
            "nref": len(idx),
            "gap": gap,
            "kappa": kappa,
            "split": int(split),
            "ordering": int(split and gap > kappa),
            "quiet_set": int(exact),
        }
        bound = ""
        fraction = ""
        if p == 0:
            bound = min(1.0, gap / kappa) ** 2 if split else 1.0

            def pair_sum(v):
                return v.sum() ** 2 - v @ v

            b = np.where(quiet, beta(0.1), beta(0.1 * g.RATIOS[i]))
            fraction = pair_sum(b[idx]) / pair_sum(np.sort(b)[-len(idx) :])
            assert bound - 1e-12 <= fraction <= 1.0 + 1e-12
        rows.append(dict(**meta, bound=bound, fraction=fraction))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Use assertions")
    rows = []
    with threadpool_limits(limits=1):
        for job in g.all_jobs(a.smoke, a.work):
            rows.extend(summary(*job))
    a.out.mkdir(parents=True, exist_ok=True)
    g.writecsv(a.out / ("allocation_demo.csv" if a.smoke else "allocation.csv"), rows)
    print("Checked", len(rows), "stored rankings", flush=True)


if __name__ == "__main__":
    main()
