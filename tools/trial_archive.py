"""Verify, compare or assemble trial records from a fresh run.

Each block is copied in full. Files are never chosen by performance.
"""

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path

MAIN = (
    "ablation",
    "allocation",
    "contrasts",
    "cutoff",
    "edges",
    "field_checks",
    "field_labels",
    "initialization",
    "landscape",
    "landscape_cases",
    "matched",
    "normalized",
    "normalized_labels",
    "partitions",
    "quantity",
    "released",
    "source_indices",
    "spectra",
    "theory",
    "threshold",
    "upstream",
)
CONTROLS = (
    "compression",
    "compression_fits",
    "preprocess",
    "projectors",
    "score_checks",
)
SELECTION = (
    "geometry",
    "permutation",
    "selection_grid",
    "selection_mse",
    "selection_order",
    "selection_qso",
    "selection_stability",
)
GROUPS = {
    "controls": CONTROLS,
    "selection": SELECTION,
    "full": MAIN + CONTROLS + SELECTION,
}
ARCHIVE = Path(__file__).resolve().parents[1] / "results"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(folder, group):
    expected = {s + ".csv" for s in GROUPS[group]}
    found = {f.name for f in folder.glob("*.csv")}
    if expected != found:
        raise ValueError(
            f"Incomplete {group} inventory in {folder}. "
            f"Missing {sorted(expected - found)}, unexpected {sorted(found - expected)}"
        )
    files = {}
    for name in sorted(expected):
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Expected a nonempty regular file at {path}")
        files[name] = digest(path)
    return files


def verify(folder, group):
    """Recompute every digest and require an exact inventory, including names."""
    folder = Path(folder)
    files = inventory(folder, group)
    manifest = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    stored = {}
    for line in manifest:
        checksum, name = line.split()
        if name in stored:
            raise ValueError(f"Duplicate manifest entry for {name}")
        stored[name] = checksum
    if files != stored:
        bad = sorted(
            name
            for name in files.keys() | stored.keys()
            if files.get(name) != stored.get(name)
        )
        raise ValueError(f"Digest or inventory mismatch in {folder}: {bad}")
    print(f"Verified {len(files)} files in {folder}")
    return files


def index(folder, group):
    """Record byte checksums once, after the experiment's numerical checks."""
    folder = Path(folder).resolve()
    if folder.is_relative_to(ARCHIVE.resolve()):
        raise ValueError("The archived manifest is read-only")
    files = inventory(folder, group)
    with (folder / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as f:
        for name, checksum in files.items():
            f.write(f"{checksum}  {name}\n")
    print(f"Recorded {len(files)} file digests in {folder}")


def combine(full, controls, selection, dest):
    """Use all 21 main files and the complete 5- and 7-file reruns."""
    sources = [
        (full, "full", MAIN),
        (controls, "controls", CONTROLS),
        (selection, "selection", SELECTION),
    ]
    dest = Path(dest).resolve()
    if dest.is_relative_to(ARCHIVE.resolve()) or dest.exists():
        raise ValueError("Choose a new destination outside the archived results")
    copies = {}
    for src, group, stems in sources:
        src = Path(src).resolve()
        if dest.is_relative_to(src):
            raise ValueError("Keep the combined directory outside each source")
        hashes = verify(src, group)
        for stem in stems:
            name = stem + ".csv"
            copies[name] = (src / name, hashes[name])
    dest.mkdir(parents=True)
    for name, (source, checksum) in sorted(copies.items()):
        shutil.copyfile(source, dest / name)
        if digest(dest / name) != checksum:
            raise ValueError(f"Copy mismatch for {name}")
    index(dest, "full")


def compare_records(reference, candidate):
    """Compare complete records, ignoring row order and the runtime column."""
    with (
        reference.open(encoding="utf-8-sig", newline="") as source,
        candidate.open(encoding="utf-8-sig", newline="") as target,
    ):
        left, right = csv.reader(source), csv.reader(target)
        header = next(left, [])
        if not header or len(header) != len(set(header)) or header != next(right, []):
            raise ValueError(f"Column mismatch in {reference.name}")
        index = header.index("seconds") if "seconds" in header else None

        def records(reader):
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(
                        f"Invalid row {reader.line_num} in {reference.name}"
                    )
                if index is not None:
                    del row[index]
                yield tuple(row)

        remaining = Counter(records(left))
        total = remaining.total()
        remaining.subtract(records(right))
        return total, (+remaining).total(), (-remaining).total()


def compare(folder, group):
    """Require the same trial records as the release for a reference-platform rerun."""
    folder = Path(folder).resolve()
    if folder == ARCHIVE.resolve():
        raise ValueError("Choose a separate rerun directory")
    verify(ARCHIVE, "full")
    files = verify(folder, group)
    differences = []
    records = 0
    for name in sorted(files):
        count, missing, extra = compare_records(ARCHIVE / name, folder / name)
        records += count
        if missing or extra:
            differences.append(f"{name} ({missing} missing, {extra} extra)")
    if differences:
        raise ValueError("Trial differences: " + ", ".join(differences))
    print(
        f"Matched {records:,} trial records in {len(files)} files, excluding seconds."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    for action in ["index", "verify", "compare"]:
        p = commands.add_parser(action)
        p.add_argument("--group", choices=GROUPS, default="full")
        p.add_argument("--results", type=Path, required=True)
    p = commands.add_parser("combine")
    for field in ("full", "controls", "selection", "dest"):
        p.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "combine":
        combine(args.full, args.controls, args.selection, args.dest)
    elif args.action == "compare":
        compare(args.results, args.group)
    elif args.action == "verify":
        verify(args.results, args.group)
    else:
        index(args.results, args.group)


if __name__ == "__main__":
    main()
