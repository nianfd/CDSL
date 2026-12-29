"""Compare a rebuilt set of manuscript tables and plotting inputs with the release."""

import argparse
import csv
import math
from itertools import zip_longest
from pathlib import Path

if __package__:
    from . import paper_tables
else:
    import paper_tables

ROOT = Path(__file__).resolve().parents[1]


def table_differences(candidate):
    """Compare LaTeX at the precision actually printed, including bold ties."""
    original = paper_tables.render(ROOT / "tables")
    rebuilt = paper_tables.render(candidate)
    if original.keys() != rebuilt.keys() or len(original) != 6:
        raise ValueError("Expected the same six table environments")
    differences = []
    for name, source in original.items():
        if source == rebuilt[name]:
            continue
        rows = zip_longest(source.splitlines(), rebuilt[name].splitlines())
        changed = [i for i, (x, y) in enumerate(rows, 1) if x != y]
        print(f"{name} differs at LaTeX lines {changed}")
        differences.append(name)
    print(f"{len(original) - len(differences)}/{len(original)} printed tables agree")
    return differences


def csv_difference(original, candidate):
    """Compare each plotted value in order, preserving the graph edge set."""
    graph = original.name == "graph.csv"
    tol = 1e-8 if graph else 1e-10
    changed, largest = 0, 0.0
    with (
        original.open(encoding="utf-8-sig", newline="") as f,
        candidate.open(encoding="utf-8-sig", newline="") as g,
    ):
        a, b = csv.reader(f), csv.reader(g)
        header = next(a)
        if header != next(b):
            raise ValueError(f"Column mismatch in {original.name}")
        for left, right in zip_longest(a, b):
            if left is None or right is None or len(left) != len(right):
                raise ValueError(f"Shape mismatch in {original.name}")
            for x, y in zip(left, right, strict=True):
                if x == y:
                    continue
                try:
                    u, v = float(x), float(y)
                except ValueError:
                    changed += 1
                    continue
                largest = max(largest, abs(u - v))
                if (graph and (u == 0) != (v == 0)) or not math.isclose(
                    u, v, rel_tol=1e-10, abs_tol=tol
                ):
                    changed += 1
    return changed, largest


def figure_differences(candidate):
    expected = ROOT / "figures" / "matlab" / "data"
    files = {p.name for p in expected.glob("*.csv")}
    if {p.name for p in candidate.glob("*.csv")} != files:
        raise ValueError(f"Expected all {len(files)} figure CSVs in {candidate}")
    differences = []
    for name in sorted(files):
        count, maximum = csv_difference(expected / name, candidate / name)
        if count:
            differences.append(name)
        if count or maximum:
            print(
                f"{name}: {count} outside tolerance, max absolute change {maximum:.5g}"
            )
    print(f"{len(files) - len(differences)}/{len(files)} figure inputs agree")
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for the checks on the printed tables")
    differences = table_differences(args.run / "tables")
    if not args.tables_only:
        differences += figure_differences(args.run / "matlab" / "data")
    if differences:
        raise SystemExit("Different outputs: " + ", ".join(differences))


if __name__ == "__main__":
    main()
