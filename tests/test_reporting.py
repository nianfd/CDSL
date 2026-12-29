"""Ranking, pairing and recovery controls in the published comparisons."""

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tools import paper_tables

ROOT = Path(__file__).resolve().parents[1]


class MatchedPanelTests(unittest.TestCase):
    def setUp(self):
        df = pd.read_csv(ROOT / "tables" / "matched_preprocessing.csv")
        self.rows = df[(df["case"] == "grid") & (df.second_group == "all")].copy()

    def render(self):
        # No calls to the complete-method run are needed for this panel.
        with patch.object(paper_tables, "read", return_value=self.rows) as load:
            lines = paper_tables.matched_panel().splitlines()
        load.assert_called_once_with("matched_preprocessing")
        return {
            line.split(" & ")[0]: line.split(" & ")[1:]
            for line in lines
            if " & " in line
        }

    def change_baseline(self, margin):
        mask = (self.rows.source == "isotropic") & (self.rows.method == "ALP_B1_24")
        self.assertEqual(mask.sum(), 1)
        self.rows.loc[mask, "error"] = self.rows.loc[mask, "cdsl"] + margin
        self.rows.loc[mask, ["diff", "lo", "hi"]] = [margin, margin - 0.2, margin + 0.2]

    def test_negative_gain_and_lower_comparator_error(self):
        self.change_baseline(-1.0)
        rows = self.render()
        base = rows["Transformed references $B_1$"]
        cdsl = rows[r"\textbf{CDSL (ours) on $B_1$}"]
        self.assertTrue(base[0].startswith(r"\textbf{"))
        self.assertTrue(base[1].startswith("-1.00"))
        self.assertFalse(cdsl[0].startswith(r"\textbf{"))
        self.assertTrue(cdsl[2].startswith(r"\textbf{"))

    def test_both_displayed_minima_are_marked(self):
        self.change_baseline(0)
        rows = self.render()
        first = rows["Transformed references $B_1$"][0]
        self.assertTrue(first.startswith(r"\textbf{"))
        self.assertEqual(first, rows[r"\textbf{CDSL (ours) on $B_1$}"][0])

    def test_an_unmatched_reference_error_is_rejected(self):
        self.rows.loc[self.rows.method == "ALP_B1_24", "cdsl"] += 0.1
        with self.assertRaises(AssertionError):
            self.render()


if __name__ == "__main__":
    unittest.main()
