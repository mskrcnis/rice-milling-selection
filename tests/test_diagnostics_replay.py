"""Focused offline tests; no author checkout, model or manuscript targets."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    from src import diagnostics_replay as replay
except ImportError:
    import diagnostics_replay as replay


MODULE_DIR = Path(replay.__file__).resolve().parent
DEFAULT_INPUT = (MODULE_DIR.parent if MODULE_DIR.name == "src" else MODULE_DIR) / "inputs"


class DiagnosticReplayTests(unittest.TestCase):
    def test_paired_rank_support_and_centering_use_different_denominators(self):
        bins = [
            {"distinct_lines": 1, "groups": 1, "paired_rank_groups": 0,
             "field_cmae_sum": 0., "pc_cmae_sum": 0., "field_rho_sum": 0., "pc_rho_sum": 0.},
            {"distinct_lines": 3, "groups": 2, "paired_rank_groups": 2,
             "field_cmae_sum": 4., "pc_cmae_sum": 1., "field_rho_sum": .5, "pc_rho_sum": 1.5},
        ]
        r = replay._paired(bins)
        self.assertEqual(r["groups"], 3)
        self.assertEqual(r["rank_groups"], 2)
        self.assertEqual(r["delta_rho"], .5)
        self.assertEqual(r["delta_cmae"], 1.)
        self.assertEqual(replay._paired(bins, minimum_lines=3)["delta_cmae"], 1.5)

    def test_missing_draw_is_not_silently_dropped(self):
        self.assertIsNone(replay._complete_mean([.2, None, .5]))
        self.assertAlmostEqual(replay._complete_mean([.1, .2, .3]), .2)
        self.assertIsNone(replay._paired([])["delta_rho"])

    def test_immutable_input_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary)
            shutil.copytree(DEFAULT_INPUT, p / "inputs")
            target = p / "inputs" / "sampling_diagnostics.json"
            target.write_text(target.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Immutable diagnostic input changed"):
                replay.build(p / "inputs", p / "tables")
            self.assertFalse((p / "tables").exists())

    def test_two_clean_replays_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary)
            first = replay.build(DEFAULT_INPUT, p / "a")
            second = replay.build(DEFAULT_INPUT, p / "b")
            self.assertEqual(first, second)
            self.assertEqual(len(first["outputs"]), 7)
            self.assertEqual(sum(first["table_rows"].values()), 80)
            for source in (p / "a").iterdir():
                self.assertEqual(source.read_bytes(), (p / "b" / source.name).read_bytes())

    def test_output_cannot_overwrite_immutable_input_directory(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            replay.build(DEFAULT_INPUT, DEFAULT_INPUT)

    def test_metadata_provenance_has_unchanged_source_digests(self):
        d = json.loads((DEFAULT_INPUT / "source_provenance.json").read_text())
        self.assertTrue(d["sources"])
        for row in d["sources"]:
            self.assertEqual(row["sha256_before"], row["sha256_after"])
            self.assertEqual(row["sha256"], row["sha256_before"])
            self.assertFalse(Path(row["source_file"]).is_absolute())
        self.assertEqual(d["new_model_fits"], 0)
        self.assertEqual(d["new_inference_calls"], 0)


if __name__ == "__main__":
    unittest.main()
