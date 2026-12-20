"""Checks on saved evidence only; no model imports, fitting or prediction."""
import csv
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import ROOT, load_scores, reconstruct


class SavedEvidenceTests(unittest.TestCase):
    def test_reconstruction(self):
        with tempfile.TemporaryDirectory(prefix="rice scoring with spaces ") as folder:
            out = Path(folder)
            result = reconstruct(ROOT / "data/seed_scores.csv", out)
            self.assertEqual(result["method_direction_averages"], 220)
            for reference in (ROOT / "reference").glob("*.csv"):
                self.assertEqual(reference.read_bytes(), (out / reference.name).read_bytes())

    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "scores.csv"
            lines = (ROOT / "data/seed_scores.csv").read_text().splitlines()
            lines[-1] = lines[-2]
            file.write_text("\n".join(lines) + "\n")
            with self.assertRaises(AssertionError):
                load_scores(file)

    def test_known_direction_reversal(self):
        _, values, pairs = load_scores(ROOT / "data/seed_scores.csv")
        for source, target in pairs:
            gap = values[source, target, "Global"] - values[source, target, "Uncentered"]
            self.assertEqual(gap > 0, target == "Uruguay")
            learned_gap = values[source, target, "Global"] - values[source, target, "Fixed-half"]
            self.assertEqual(learned_gap < 0, target == "Uruguay")


if __name__ == "__main__":
    unittest.main()
