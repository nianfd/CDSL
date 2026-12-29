"""Entry point for the CDSL experiment archive. Invocations start at this file.

Only 'fetch' contacts the upstream data host. All other stages use local files.
A full or smoke run writes to a new working area outside the archived results.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EX = ROOT / "experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "summary",
            "demo",
            "recover",
            "test",
            "hashes",
            "fetch",
            "tables",
            "figdata",
            "check",
            "selection",
            "selection-smoke",
            "controls",
            "smoke",
            "full",
        ],
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "cache",
        help="Verified upstream code and spectra",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs",
        help="Destination root for trial and derived data",
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="Read a complete result directory instead of the archived trials",
    )
    parser.add_argument(
        "--details", action="store_true", help="Show all settings in summary"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--project", type=Path, default=EX / "julia")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    reads = ("summary", "hashes", "tables", "figdata", "check")
    if a.results is not None and a.action not in reads:
        parser.error("--results is only for reading an existing trial directory")
    if a.details and a.action != "summary":
        parser.error("--details applies to summary only")
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH")])
    )
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = "1"
    cache = a.cache.expanduser().resolve()
    out = a.output.expanduser().resolve()
    inputs = (a.results or ROOT / "results").expanduser().resolve()
    read_args = ["--results", inputs]
    if a.action in ("tables", "figdata") and out.is_relative_to(inputs):
        raise ValueError("Keep derived files outside the input trial directory")
    for dest in (out, cache):
        if dest == ROOT:
            raise ValueError(
                "Choose a separate working directory outside the project root itself"
            )
        for part in (
            "analysis",
            "cdsl",
            "experiments",
            "results",
            "figures",
            "tables",
            "tools",
            "tests",
            "examples",
            "docs",
        ):
            if dest.is_relative_to(ROOT / part):
                raise ValueError(
                    f"Choose a separate output and cache path, outside {part}"
                )

    def call(*params):
        cmd = [sys.executable, "-B", *map(str, params)]
        print("+", subprocess.list2cmdline(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True, cwd=ROOT, env=env)

    def record(group, directory):
        call(
            "tools/trial_archive.py", "index", "--group", group, "--results", directory
        )

    if a.action == "summary":
        return call(
            "tools/paper_summary.py", *read_args, *(["--details"] if a.details else [])
        )
    if a.action == "demo":
        return call("examples/cluster.py")
    if a.action == "recover":
        return call("examples/recover.py")
    if a.action == "test":
        return call("-m", "unittest", "discover", "-s", "tests", "-v")
    if a.action == "hashes":
        return call("tools/trial_archive.py", "verify", *read_args)
    if a.action == "fetch":
        return call(EX / "fetch.py", "--cache", cache)
    if a.action == "check":
        call("tools/check_results.py", "--cache", cache, *read_args)
        return call("tools/check_selection.py", "--cache", cache, *read_args)
    if a.action in ("tables", "figdata"):
        call("tools/trial_archive.py", "verify", *read_args)
    if a.action == "tables":
        call("tools/summarize.py", *read_args, "--dest", out / "tables")
        call("tools/selection_tables.py", *read_args, "--tables", out / "tables")
        call("tools/paired_evidence.py", *read_args, "--dest", out / "tables")
        call(
            "tools/paper_tables.py",
            "--tables",
            out / "tables",
            "--output",
            out / "paper_tables.txt",
        )
        if a.dry_run or (cache / "public" / "truth.mat").is_file():
            call(
                "tools/field_diagnostics.py",
                *read_args,
                "--cache",
                cache,
                "--dest",
                out / "tables",
            )
        else:
            print(
                "Class-level map diagnostics require the upstream truth.mat. See docs/reproduction.md."
            )
        return
    if a.action == "figdata":
        return call(
            "tools/plot_data.py",
            *read_args,
            "--cache",
            cache,
            "--dest",
            out / "matlab" / "data",
        )

    root = out / a.action
    if root.exists() and any(root.iterdir()) and not a.dry_run:
        raise FileExistsError(
            f"{root} already has files. Use --output for an independent run."
        )
    call(EX / "fetch.py", "--cache", cache, "--offline")
    work = root / "work"
    res = root / "results"
    opt = ["--out", res]
    if a.action in ("smoke", "selection-smoke"):
        opt.append("--smoke")
    basic = [*opt, "--workers", str(a.workers)]
    combined = [
        *basic,
        "--julia",
        a.julia,
        "--project",
        a.project.resolve(),
        "--cache",
        cache,
    ]

    def fit_controls():
        call(EX / "score_checks.py", "--cache", cache, *basic)
        call(EX / "preprocess.py", "--work", work / "preprocess", *combined)
        call(EX / "compression.py", "--work", work / "compression", *basic)

    if a.action == "controls":
        fit_controls()
        call(
            "tools/check_results.py",
            "--results",
            res,
            "--cache",
            cache,
            "--only",
            "controls",
            "--strict-inputs",
        )
        record("controls", res)
        print("Control results:", res)
        return
    if a.action in ("selection", "selection-smoke", "full"):
        for case in ("qso", "grid"):
            call(
                EX / "selection.py",
                "--case",
                case,
                "--work",
                work / "selection",
                *combined,
            )
        call(EX / "reference_checks.py", "--cache", cache, *basic)
        call(EX / "field_geometry.py", "--cache", cache, *opt)
        if a.action == "selection":
            call(
                "tools/check_selection.py",
                "--cache",
                cache,
                "--results",
                res,
                "--strict-inputs",
            )
            call(
                "tools/selection_tables.py",
                "--results",
                res,
                "--tables",
                root / "tables",
                "--standalone",
            )
            record("selection", res)
            print("Selection results:", res)
            return
        if a.action == "selection-smoke":
            call(
                "tools/check_selection.py",
                "--results",
                res,
                "--cache",
                cache,
                "--smoke",
            )
            return
    grid = work / "grid"
    call(EX / "landscape.py", "--work", grid, *combined)
    for name in ["contrasts", "ablation"]:
        call(EX / (name + ".py"), "--work", grid, *basic)
    call(EX / "allocation.py", "--work", grid, *opt)
    call(EX / "tsc_check.py", *basic)
    call(
        EX / "matched.py",
        "--mode",
        "grid",
        "--grid",
        grid,
        "--work",
        work / "matched",
        *combined,
    )
    call(EX / "matched.py", "--mode", "size", "--work", work / "size", *combined)
    if a.action == "full":
        call(
            EX / "matched.py",
            "--mode",
            "cutoff",
            "--grid",
            grid,
            "--work",
            work / "cutoff",
            *combined,
        )
        call(EX / "edge_diagnostic.py", "--work", grid, *basic)
        call(EX / "initialization.py", "--work", work / "initialization", *combined)
        call(EX / "replay.py", "--work", work / "replay", *combined)
        call(EX / "released.py", "--work", work / "released", *combined)
        call(EX / "normalized.py", "--cache", cache, *opt)
    call(EX / "spectra.py", "--work", work / "field", *combined)
    call(EX / "field_checks.py", "--work", work / "controls", *combined)
    fit_controls()
    if a.action == "full":
        call(
            "tools/check_results.py",
            "--results",
            res,
            "--cache",
            cache,
            "--only",
            "grid",
            "field",
            "quantity",
            "source",
            "controls",
            "--strict-inputs",
        )
        call(
            "tools/check_selection.py",
            "--cache",
            cache,
            "--results",
            res,
            "--strict-inputs",
        )
        record("full", res)
        analysis = root / "analysis"
        call(
            EX / "heldout_qso.py",
            "--results",
            res,
            "--cache",
            cache,
            "--julia",
            a.julia,
            "--project",
            a.project.resolve(),
            "--workers",
            str(a.workers),
            "--field-work",
            work / "field",
            "--out",
            analysis / "heldout_qso.csv",
        )
        call(
            "tools/score_stability.py",
            "--results",
            res,
            "--out",
            analysis / "score_stability.csv",
        )
        call("tools/paired_evidence.py", "--results", res, "--dest", root / "tables")
        call("tools/summarize.py", "--results", res, "--dest", root / "tables")
        call("tools/selection_tables.py", "--results", res, "--tables", root / "tables")
        call(
            "tools/paper_tables.py",
            "--tables",
            root / "tables",
            "--output",
            root / "paper_tables.txt",
        )
        call(
            "tools/field_diagnostics.py",
            "--results",
            res,
            "--cache",
            cache,
            "--dest",
            root / "tables",
        )
        call(
            "tools/plot_data.py",
            "--results",
            res,
            "--cache",
            cache,
            "--dest",
            root / "matlab" / "data",
        )
    else:
        call("tools/check_smoke.py", res)
    print("Results:", res)


if __name__ == "__main__":
    main()
