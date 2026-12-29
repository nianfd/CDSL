"""File integrity and the numerical tolerances used for figure comparisons."""

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from experiments import fetch
from tools.compare_outputs import csv_difference


class FileChecks(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_verified_download_and_offline_reuse(self):
        content = b"sample bytes"
        entries = {"cluster.jl": hashlib.sha256(content).hexdigest()}
        with patch.object(
            fetch, "urlopen", side_effect=[TimeoutError("timeout"), io.BytesIO(content)]
        ) as network:
            fetch.verify(self.work, entries, offline=False)
            fetch.verify(self.work, entries, offline=True)
            self.assertEqual(network.call_count, 2)
            calls = [c.args[0].full_url for c in network.call_args_list]
            self.assertTrue(all(fetch.REVISION in url for url in calls))
            self.assertIn("api.github.com", calls[1])
            target = self.work / "raw" / "cluster.jl"
            self.assertEqual(target.read_bytes(), content)
            target.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                fetch.verify(self.work, entries, offline=False)
            self.assertEqual(network.call_count, 2)
            self.assertEqual(target.read_bytes(), b"changed")

    def test_unverified_download_never_enters_the_cache(self):
        with (
            patch.object(fetch, "urlopen", return_value=io.BytesIO(b"bad data")),
            self.assertRaisesRegex(ValueError, "mismatch"),
        ):
            fetch.verify(self.work, {"cluster.jl": "0" * 64}, offline=False)
        self.assertFalse((self.work / "raw" / "cluster.jl").exists())

    def test_graph_weights_allow_roundoff_but_preserve_edge_support(self):
        reference = self.work / "graph.csv"
        candidate = self.work / "other.csv"
        reference.write_text("a,b\n0,1\n", encoding="ascii")
        candidate.write_text("a,b\n0,0.999999999\n", encoding="ascii")
        self.assertEqual(csv_difference(reference, candidate)[0], 0)
        candidate.write_text("a,b\n1e-12,1\n", encoding="ascii")
        self.assertEqual(csv_difference(reference, candidate)[0], 1)
        candidate.write_text("a,b\n0,1\n0,1\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "Shape"):
            csv_difference(reference, candidate)


if __name__ == "__main__":
    unittest.main()
