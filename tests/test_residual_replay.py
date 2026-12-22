"""Focused tests of the public aggregation boundary; no training dependencies."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' if (ROOT / 'src').is_dir() else ROOT))
import residual_replay as replay


class ResidualReplayTests(unittest.TestCase):
    def test_historical_cell_and_entry_weights_are_distinct(self):
        def row(trial, n, rho, cmae, b2, var):
            return dict(trial=trial, entries=n, rho=rho, cmae=cmae,
                        prediction_sd=0., observed_sd=0., sse=n*(b2+var),
                        bias_squared=b2, residual_variance=var, correct_pair=None)
        result = replay.aggregate([row(1, 1, None, 0., 9., 0.),
                                   row(1, 3, .5, 2., 1., 8.),
                                   row(2, 2, 1., 4., 25., 39.)])
        self.assertEqual(result['cmae'], 2.5)
        self.assertEqual(result['rho'], .75)
        self.assertEqual(result['rmse'], 5.5)
        self.assertEqual(result['bias_squared'], 14.)
        self.assertEqual(result['residual_variance'], 22.5)
        self.assertNotEqual(result['rmse']**2,
                            result['bias_squared']+result['residual_variance'])

    def test_changed_input_fails_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in ('residual_cells.csv.gz', 'residual_manifest.json'):
                shutil.copyfile(ROOT / 'inputs' / filename, root / filename)
            path = root / 'residual_cells.csv.gz'
            path.write_bytes(path.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                replay.load(root)

    def test_missing_cell_fails_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = ROOT / 'inputs' / 'residual_cells.csv.gz'
            with gzip.open(path, 'rt', newline='') as stream:
                rows = list(csv.reader(stream))
            del rows[1]
            stream = io.StringIO(newline='')
            csv.writer(stream, lineterminator='\n').writerows(rows)
            payload = gzip.compress(stream.getvalue().encode(), mtime=0)
            (root / path.name).write_bytes(payload)
            manifest = json.loads((ROOT / 'inputs' / 'residual_manifest.json').read_text())
            manifest['records'] -= 1
            manifest['input_sha256'] = hashlib.sha256(payload).hexdigest()
            (root / 'residual_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Incomplete residual method support'):
                replay.load(root)

    def test_pair_count_identity(self):
        cells = replay.load(ROOT / 'inputs')
        for method in ('primary', 'same_level_ridge'):
            all_rows = replay.aggregate(replay.select(cells, 'G3', method))
            large = replay.aggregate(replay.select(cells, 'G3', method, minimum_genotypes=3))
            pairs = replay.aggregate(replay.select(cells, 'G3', method, exact_genotypes=2))
            identity = (pairs['groups'] + all_rows['ranked']*all_rows['rho']
                        - large['ranked']*large['rho'])/2
            self.assertAlmostEqual(identity, pairs['correct_pairs'], places=12)

    def test_pairing_rejects_mismatched_groups(self):
        a = [dict(trial=1, fold=1, rho=.5, cmae=1.)]
        b = [dict(trial=1, fold=2, rho=.5, cmae=1.)]
        with self.assertRaisesRegex(ValueError, 'Unpaired contrast support'):
            replay.contrast(a, b)


if __name__ == '__main__':
    unittest.main()
