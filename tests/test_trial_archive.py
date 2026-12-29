"""Availability and isolation of rerun records."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import trial_archive as trials

ROOT = Path(__file__).resolve().parents[1]


class RunArchiveTests(unittest.TestCase):
    def setUp(self):
        work = self.enterContext(tempfile.TemporaryDirectory(prefix="CDSL trials "))
        self.work = Path(work)
        self.enterContext(redirect_stdout(io.StringIO()))

    def create(self, group):
        directory = self.work / group
        directory.mkdir()
        for stem in trials.GROUPS[group]:
            (directory / (stem + ".csv")).write_text(
                "group\n" + group, encoding="ascii"
            )
        trials.index(directory, group)
        return directory

    def test_platform_groups_are_indivisible(self):
        sources = [self.create(g) for g in ["full", "controls", "selection"]]
        dest = self.work / "assembled"
        trials.combine(*sources, dest)
        self.assertEqual(len(trials.verify(dest, "full")), 33)
        for filename in dest.glob("*.csv"):
            parent = next(f for f in reversed(sources) if (f / filename.name).exists())
            self.assertEqual(
                filename.read_bytes(), (parent / filename.name).read_bytes()
            )
        with self.assertRaises(ValueError):
            trials.combine(*sources, dest)

    def test_corrupt_files_are_rejected(self):
        directory = self.create("controls")
        (directory / "preprocess.csv").write_text("bad", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "preprocess.csv"):
            trials.verify(directory, "controls")
        with self.assertRaises(FileExistsError):
            trials.index(directory, "controls")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            trials.inventory(directory, "full")

    def test_timing_and_row_order_do_not_change_results(self):
        left, right = self.work / "left.csv", self.work / "right.csv"
        left.write_text("id,seconds,error\n1,0.4,9\n2,0.5,8\n")
        right.write_text("id,seconds,error\n2,0.1,8\n1,0.7,9\n")
        self.assertEqual(trials.compare_records(left, right), (2, 0, 0))
        right.write_text("id,seconds,error\n2,0.1,9\n1,0.7,8\n")
        self.assertEqual(trials.compare_records(left, right), (2, 2, 2))

    def test_duplicate_rows_and_graph_eigenvalues_are_checked(self):
        left, right = self.work / "left.csv", self.work / "right.csv"
        left.write_text("id,graph_second\n1,0.2\n1,0.2\n")
        right.write_text("id,graph_second\n1,0.2\n1,0.21\n")
        self.assertEqual(trials.compare_records(left, right), (2, 1, 1))
        right.write_text("id,graph_second\n1,0.2\n")
        self.assertEqual(trials.compare_records(left, right), (2, 1, 0))
        right.write_text("id,graph_second\n1\n")
        with self.assertRaisesRegex(ValueError, "Invalid row"):
            trials.compare_records(left, right)
        right.write_text("id,seconds\n1,0.2\n")
        with self.assertRaisesRegex(ValueError, "Column mismatch"):
            trials.compare_records(left, right)

    def test_two_valid_manifests_can_hold_different_results(self):
        reference = self.create("full")
        controls = self.create("controls")
        with patch.object(trials, "ARCHIVE", reference):
            with self.assertRaisesRegex(ValueError, "Trial differences"):
                trials.compare(controls, "controls")
            with self.assertRaisesRegex(ValueError, "separate rerun"):
                trials.compare(reference, "full")

    def test_readers_point_to_the_custom_trial_directory(self):
        folder = self.work / "run" / "results"
        for cmd in ("summary", "tables", "check", "hashes", "figdata"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    str(ROOT / "reproduce.py"),
                    cmd,
                    "--dry-run",
                    "--results",
                    str(folder),
                ],
                cwd=self.work,
                capture_output=True,
                text=True,
                check=True,
            )
            for line in result.stdout.splitlines():
                if line.startswith("+ ") and "paper_tables.py" not in line:
                    self.assertIn("--results", line)
                    self.assertIn(str(folder.resolve()), line)


if __name__ == "__main__":
    unittest.main()
