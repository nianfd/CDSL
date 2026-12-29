"""Trace paired reference partitions from clustering to recovery in Tables 1 and 5.

One observation in this summary is a training fit (seed, band profile).
Average the six full-signal losses within that fit, never across unpaired rows.
Run with Python 3.10+ from the repository. No network access or refitting.
"""

import argparse
import csv
from collections import Counter, defaultdict
from math import fsum, isclose, isfinite
from pathlib import Path

OURS = "CDSL"
FIXED = "ALP_B1_24"
FULL = "ALP_scaled_unit_24"
BUDGETS = {(s, m) for s in ("dense", "bands") for m in (16, 32, 64)}
TOL = 1e-12


def records(folder, name):
    with (folder / (name + ".csv")).open(newline="", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            yield (int(r["seed"]), r["source"]), r


def binary_partition(text, ids):
    """Class identity is arbitrary. Compare each reference with the first."""
    if text[:1] != "p" or set(text[1:]) - {"0", "1"}:
        raise ValueError("Expected binary labels from the paired grid")
    bits = text[1:]
    return tuple(bits[i] == bits[ids[0]] for i in ids)


def outcome(d):
    if abs(d) <= TOL:
        return "equal"
    return "lower" if d > 0 else "higher"


def summarize(folder):
    if not __debug__:
        raise RuntimeError("Run without -O so that all consistency checks are active.")
    fits = {}
    for key, r in records(folder, "compression_fits"):
        assert key not in fits
        fits[key] = r
    assert Counter(k[1] for k in fits) == {"diagonal": 2000, "isotropic": 2000}
    loss = defaultdict(dict)
    for key, r in records(folder, "compression"):
        assert all(r[h] == fits[key][h] for h in ("input_sha", "test_sha", "clean_sha"))
        entry = (r["sensor"], int(r["m"]))
        assert entry in BUDGETS and entry not in loss[key]
        scores = {a: float(r[a]) for a in (OURS, FIXED, FULL)}
        assert all(isfinite(x) and x >= 0 for x in scores.values())
        loss[key][entry] = scores

    training = defaultdict(dict)
    for key, r in records(folder, "preprocess"):
        tag = r["method"]
        if r["case"] != "grid" or tag not in (OURS, FIXED, FULL):
            continue
        assert tag not in training[key] and r["input_sha"] == fits[key]["input_sha"]
        assert len(r["labels"]) == 1 + int(r["n"])
        assert isclose(
            float(r["error"]), 100 * int(r["wrong"]) / int(r["n"]), abs_tol=1e-10
        )
        training[key][tag] = r

    assert set(loss) == set(training) == set(fits)
    counts = defaultdict(Counter)
    for key, fit in fits.items():
        rows = training[key]
        ours = rows[OURS]
        ids = tuple(map(int, ours["reference_ids"].split()))
        assert len(ids) == len(set(ids)) == int(fit["nref"])
        assert 0 <= min(ids) <= max(ids) < int(ours["n"])
        assert fit["partition"] == ours["labels"]
        assert set(loss[key]) == BUDGETS
        assert ours["fit_sha"] == rows[FIXED]["fit_sha"]
        ref = binary_partition(ours["labels"], ids)
        for method in (FIXED, FULL):
            other = rows[method]
            assert other["reference_ids"] == ours["reference_ids"]
            assert other["n"] == ours["n"]
            same = ref == binary_partition(other["labels"], ids)
            gains = [s[method] - s[OURS] for s in loss[key].values()]
            rec = outcome(fsum(gains) / len(BUDGETS))
            if same:
                assert max(map(abs, gains)) < TOL
            # Only the fixed-input variant also shares the final assignment
            # step with CDSL for the full training set in Table 1.
            if method == FIXED:
                ce = outcome(int(other["wrong"]) - int(ours["wrong"]))
                if same:
                    assert ce == "equal"
            else:
                ce = "n/a"
            for profile in (key[1], "both"):
                c = counts[method, profile]
                c["total"] += 1
                c["same" if same else "different"] += 1
                if not same:
                    c["mse_" + rec] += 1
                    if method == FIXED:
                        c["ce_" + ce] += 1
                        c["lower_both"] += int(ce == "lower" and rec == "lower")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    print("Label agreement on references, then outcomes among changed partitions.")
    print("Lower and higher refer to CDSL. MSE is averaged within each fit.")
    for key, counts in sorted(summarize(args.results).items()):
        print(*key, dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
