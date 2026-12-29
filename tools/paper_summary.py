"""Recalculate the paper's headline comparisons with the Python standard library.

All inputs are trial records, never the rounded values in tables/. The two
parts of Table 1 use separate runs. Pair by profile and seed within each run.
"""

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parents[1] / "results"
PROFILES = {"isotropic": "Isotropic", "diagonal": "Anisotropic"}
FILES = (
    "landscape_cases",
    "landscape",
    "matched",
    "preprocess",
    "spectra",
    "compression",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder):
    manifest = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    hashes = {name: digest for digest, name in map(str.split, manifest)}
    for stem in FILES:
        name = stem + ".csv"
        with (folder / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == hashes.get(name), f"Checksum mismatch for {name}")


def rows(folder, name):
    with (folder / f"{name}.csv").open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def put(mapping, key, value):
    require(key not in mapping, f"Duplicate record for {key}")
    mapping[key] = value


def ce(row, n):
    wrong = int(row["wrong"])
    value = 100 * wrong / n
    require(0 <= wrong <= n, "Incorrect error count")
    require(math.isclose(float(row["error"]), value, abs_tol=1e-10), "CE mismatch")
    return value


def cluster_cells(folder):
    # Use the paper's unequal-power grid, including the six-per-class column.
    design = {}
    for row in rows(folder, "landscape_cases"):
        if float(row["ratio"]) > 1:
            put(design, (row["profile"], row["seed"]), row)
    require(len(design) == 4000, "Expected 4,000 profile/seed pairs")

    complete = defaultdict(dict)
    for file, method in (("landscape", "CDSL"), ("matched", "ALP20")):
        for row in rows(folder, file):
            key = row["profile"], row["seed"]
            if row["method"] != method or key not in design:
                continue
            case = design[key]
            if method == "ALP20":
                require(row["input_sha"] == case["input_sha"], f"Input mismatch {key}")
            put(complete[key], method, ce(row, int(case["n"])))

    fixed = defaultdict(dict)
    for row in rows(folder, "preprocess"):
        if row["case"] == "grid" and row["method"] in {"CDSL", "ALP_B1_24"}:
            put(fixed[row["source"], row["seed"]], row["method"], row)
    require(design.keys() == complete.keys() == fixed.keys(), "Unpaired training runs")

    cells = defaultdict(list)
    for key, case in design.items():
        n = int(case["n"])
        base, ours = fixed[key]["ALP_B1_24"], fixed[key]["CDSL"]
        for name in ("input_sha", "fit_sha", "reference_ids", "nfit", "n"):
            require(base[name] == ours[name] != "", f"Unmatched {name} for {key}")
        ids = [int(item) for item in ours["reference_ids"].split()]
        require(len(set(ids)) == len(ids) == int(ours["nfit"]), f"Bad references {key}")
        require(
            int(ours["n"]) == n and min(ids) >= 0 and max(ids) < n, f"Bad index {key}"
        )
        cell = key[0], float(case["ratio"]), int(case["count"])
        cells[cell].append(
            (complete[key]["ALP20"], complete[key]["CDSL"], ce(base, n), ce(ours, n))
        )
    expected = {
        (profile, ratio, count)
        for profile in PROFILES
        for ratio in (75.75, 150.5, 225.25, 300)
        for count in (6, 80, 153, 226, 300)
    }
    require(cells.keys() == expected, "Unexpected noise powers or sample counts")
    require(all(len(group) == 100 for group in cells.values()), "Incomplete cells")
    return {key: tuple(map(fmean, zip(*group))) for key, group in cells.items()}


def field_pairs(folder):
    # Only the primary foreground-pixel comparison uses the training mean.
    protocols = {
        ("qso", "supplied"): ("Supplied quasars", "ALP64", 50, 800),
        ("qso", "centered"): ("Centered quasars", "ALP64", 50, 800),
        ("pines", "training_mean"): ("Indian Pines", "ALP", 10, 10249),
    }
    pairs = defaultdict(lambda: defaultdict(dict))
    for row in rows(folder, "spectra"):
        protocol = row["case"], row["source"]
        if protocol not in protocols or row["scope"] != "all":
            continue
        label, baseline, _, n = protocols[protocol]
        if row["method"] in {baseline, "CDSL"}:
            ce(row, n)
            put(pairs[label][row["seed"]], row["method"], int(row["wrong"]))
    for label, baseline, draws, n in protocols.values():
        group = pairs[label]
        require(len(group) == draws, f"Missing draws for {label}")
        values = [
            Decimal(100 * sum(row[method] for row in group.values())) / (draws * n)
            for method in (baseline, "CDSL")
        ]
        yield label, draws, *values


def recovery(folder):
    # Full-signal MSE. The comparator pools class covariances, retaining both powers.
    groups = defaultdict(dict)
    for row in rows(folder, "compression"):
        key = row["source"], row["sensor"], int(row["m"])
        losses = float(row["single_class"]), float(row["CDSL"])
        require(all(math.isfinite(x) and x > 0 for x in losses), f"Invalid MSE {key}")
        put(groups[key], row["seed"], losses)
    expected = {
        (profile, sensor, m)
        for profile in PROFILES
        for sensor in ("dense", "bands")
        for m in (16, 32, 64)
    }
    require(groups.keys() == expected, "Incomplete sensor or measurement design")
    for key, pairs in sorted(groups.items()):
        require(len(pairs) == 2000, f"Missing losses for {key}")
        require(pairs.keys() == groups[key[0], "dense", 16].keys(), "Unmatched budgets")
        pooled, separate = map(fmean, zip(*pairs.values()))
        yield key, pooled, separate, 100 * (pooled - separate) / pooled


def report(folder, details=False):
    verify(folder)
    print(f"Trial directory: {Path(folder).resolve()}")
    cells = cluster_cells(folder)
    print("Table 1 | Mean clustering error (%) and ALPCAHUS minus CDSL (points)")
    print("Comparison                ALPCAHUS    CDSL   Difference")
    wins = 0
    for profile, name in PROFILES.items():
        subset = [v for k, v in cells.items() if k[0] == profile]
        means = list(map(fmean, zip(*subset)))
        for start, target in ((0, "Complete"), (2, "Partition")):
            a, b = means[start : start + 2]
            print(f"{target:10} {name:14} {a:7.2f} {b:8.2f} {a - b:10.2f}")
        wins += sum(row[2] > row[3] for row in subset)
    print(f"Lower mean error with identical graph inputs: {wins}/{len(cells)} settings")
    if details:
        print("\nProfile, power ratio, high-noise count per class, gain (points)")
        for (profile, ratio, n), (_, _, a, b) in sorted(cells.items()):
            print(f"{PROFILES[profile]}, {ratio:g}, {n}, {a - b:.5f}")

    print("\nFig. 4 and Table 3 | Measured data, mean clustering error (%)")
    print("Data                Draws    ALPCAHUS    CDSL   Difference")
    for label, draws, a, b in field_pairs(folder):
        x, y, diff = [
            v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) for v in (a, b, a - b)
        ]
        print(f"{label:18} {draws:6} {x:11} {y:7} {diff:10}")

    results = list(recovery(folder))
    gains = [g for _, _, _, g in results]
    print("\nTable 5 | Full-signal mean squared error relative to pooled classes")
    print(
        f"Reduction over {len(gains)} settings: {min(gains):.1f}% to {max(gains):.1f}%"
    )
    if details:
        print("Profile, sensor, readings, pooled, separate, reduction (%)")
        for (profile, sensor, m), pooled, separate, gain in results:
            print(
                f"{PROFILES[profile]}, {sensor}, {m}, "
                f"{pooled:.6f}, {separate:.6f}, {gain:.4f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Show all 40 cells and 12 settings"
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
        help="Directory with trial CSVs and SHA256SUMS",
    )
    args = parser.parse_args()
    report(args.results, args.details)
