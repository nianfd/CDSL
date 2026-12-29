"""Regression checks for the paired estimates reported in the README."""

import math
import unittest
from decimal import Decimal
from pathlib import Path

from tools import paper_summary as summary

DATA = Path(__file__).resolve().parents[1] / "results"


class PaperSummaryTests(unittest.TestCase):
    def test_complete_and_matched_comparisons(self):
        cells = summary.cluster_cells(DATA)
        for profile, expected in (
            ("isotropic", (4.01, 4.03)),
            ("diagonal", (20.03, 3.46)),
        ):
            rows = [v for k, v in cells.items() if k[0] == profile]
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(a > b for _, _, a, b in rows))
            for offset, gain in zip((0, 2), expected, strict=True):
                observed = math.fsum(r[offset] - r[offset + 1] for r in rows) / len(
                    rows
                )
                self.assertAlmostEqual(observed, gain, delta=0.005)

    def test_measured_error_uses_integer_counts(self):
        fields = {name: (n, a, b) for name, n, a, b in summary.field_pairs(DATA)}
        n, before, after = fields["Centered quasars"]
        self.assertEqual(n, 50)
        self.assertEqual(before - after, Decimal("13.1775"))
        self.assertEqual(fields["Indian Pines"][0], 10)

    def test_class_pooling_uses_full_signal_loss(self):
        settings = list(summary.recovery(DATA))
        self.assertEqual(len(settings), 12)
        gains = [value for _, _, _, value in settings]
        self.assertAlmostEqual(min(gains), 1.2, delta=0.05)
        self.assertAlmostEqual(max(gains), 11.4, delta=0.05)

    def test_bad_records_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "CE mismatch"):
            summary.ce({"wrong": "1", "error": "7.0"}, 10)
        with self.assertRaisesRegex(ValueError, "Duplicate record"):
            summary.put({"seed": 1}, "seed", 2)


if __name__ == "__main__":
    unittest.main()
