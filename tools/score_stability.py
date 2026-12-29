"""Calculate the deterministic score-stability certificate on the saved designs."""

import argparse
import csv
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))
import initialization
import landscape

from cdsl import _learning as model


def radius(scores):
    assert scores.min() > 1e-30
    x = np.sort(scores)
    end = int(0.6 * len(x))
    gaps = np.sort(x[8:end] / x[7 : end - 1])
    top, second = gaps[-1], gaps[-2]
    if top < 1.5:
        return 1.5 / top
    return min(top / 1.5, np.sqrt(top / second))


def certify(source):
    with source.open(encoding="utf8") as f:
        records = {
            (r["case"], r["source"], int(r["seed"])): r
            for r in csv.DictReader(f)
            if r["case"] in ("grid", "init")
        }
    assert len(records) == 6000
    for (case, kind, seed), row in sorted(records.items()):
        if case == "grid":
            j, t = divmod(seed - landscape.SEED, 100)
            if j < 5:
                continue
            _, mats, _, quiet, _, _ = landscape.design(j // 5, j % 5, t)
            x = mats[landscape.PROFILES.index(kind)]
        else:
            j, t = divmod(seed - initialization.START, 100)
            if j == 0:
                continue
            _, x, _, quiet = initialization.design(j, t)
        s, o, *_ = model.orthogonal_scores(x, 2, 3)
        selected, gap = model.select(s, x, 2, 3)
        other, _ = model.select(o, x, 2, 3)
        a, b = radius(s), radius(o)
        distortion = (s / o).max() / (s / o).min()
        certified = distortion < max(a, b)
        matched = np.array_equal(selected, other)
        assert not certified or matched
        np.testing.assert_allclose(gap, float(row["max_gap"]), rtol=1e-7)
        for ids, prefix in [(selected, ""), (other, "plain_")]:
            assert len(ids) == int(row[prefix + "selected"])
            exact = len(ids) == int(quiet.sum()) and quiet[ids].all()
            assert int(exact) == int(row[prefix + "exact"])
        assert float(row["ordinary"]) == float(row["error"])
        yield {
            "case": case,
            "source": kind,
            "seed": seed,
            "dimension": x.shape[1],
            "corrected_radius": a,
            "ordinary_radius": b,
            "distortion": distortion,
            "certified": int(certified),
            "identical": int(matched),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs" / "score_stability.csv"
    )
    args = parser.parse_args()
    rows = list(certify(args.results / "score_checks.csv"))
    assert len(rows) == 4900
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        "Among",
        len(rows),
        "trials:",
        sum(r["certified"] for r in rows),
        "certified,",
        sum(r["identical"] for r in rows),
        "identical selections.",
    )
