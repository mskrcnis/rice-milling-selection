"""Arithmetic, integrity and offline-boundary tests; no estimator execution."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import benchmark_replay as b
from src import residual_replay as r
from src.offline import verify_inputs

class ReplayTests(unittest.TestCase):
    def test_equal_trial_weight_and_cell_centering(self):
        # First original trial has two held-out groups of unequal sizes.
        cells=[dict(trial=1,year=2000,entries=1,abs_error_sum=1,squared_error_sum=1,error_sum=1,centered_mae=0,rho=None),
               dict(trial=1,year=2000,entries=3,abs_error_sum=9,squared_error_sum=27,error_sum=9,centered_mae=2,rho=.5),
               dict(trial=2,year=2000,entries=2,abs_error_sum=8,squared_error_sum=32,error_sum=8,centered_mae=3,rho=-.5)]
        result=b.aggregate(cells)
        self.assertAlmostEqual(result['mae'],3.25)
        self.assertAlmostEqual(result['rmse'],(math.sqrt(7)+4)/2)
        self.assertAlmostEqual(result['centered_mae'],2)
        self.assertAlmostEqual(result['rho'],0)

    def test_common_defined_correlation_support(self):
        left=[dict(trial=1,fit_split='F1',rho=1),dict(trial=1,fit_split='F2',rho=.5),dict(trial=2,fit_split='F1',rho=None)]
        right=[dict(trial=1,fit_split='F1',rho=None),dict(trial=1,fit_split='F2',rho=-.5),dict(trial=2,fit_split='F1',rho=1)]
        self.assertEqual(b.paired_rho(left,right),1)
        with self.assertRaises(ValueError):b.paired_rho(left,right[:-1])

    def test_residual_mse_identity_and_pair_support(self):
        cells=r.load(ROOT/'inputs')
        for c in cells:
            self.assertAlmostEqual(c['sse']/c['entries'],c['bias_squared']+c['residual_variance'],places=9)
        for method,count in [('primary',17),('same_level_ridge',2)]:
            all_score=r.aggregate(r.select(cells,'G3',method))
            large=r.aggregate(r.select(cells,'G3',method,minimum_genotypes=3))
            pairs=r.aggregate(r.select(cells,'G3',method,exact_genotypes=2))
            self.assertEqual(pairs['correct_pairs'],count)
            self.assertAlmostEqual((18+123*all_score['rho']-105*large['rho'])/2,count,places=12)
        self.assertEqual(r.aggregate(r.select(cells,'G3','same_level_ridge',scope='omit_focal_line'))['entries'],595)
        benchmark=b.read_cells(ROOT/'inputs'/'benchmark_cells.csv.gz')
        primary=[c for c in benchmark if c['experiment']=='G3' and c['method']=='primary' and c['scope']=='omit_GID_9411']
        self.assertEqual(b.aggregate(primary)['entries'],595)

    def test_changed_input_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'inputs';shutil.copytree(ROOT/'inputs',p)
            with (p/'benchmark_cells.csv.gz').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):verify_inputs(p)

    def test_missing_input_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'inputs';shutil.copytree(ROOT/'inputs',p)
            (p/'benchmark_cells.csv.gz').unlink()
            with self.assertRaises(ValueError):verify_inputs(p)

    def test_replay_cannot_import_estimators_or_use_network(self):
        for operation in ['import sklearn','import pickle','import sys; sys.audit("socket.sendto",None,None)', 'import socket; socket.socket().connect(("127.0.0.1",1))','import subprocess; subprocess.run(["true"])']:
            code='from src.offline import install; install(); '+operation
            p=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('disabled',p.stderr)

    def test_private_workspace_and_targets_are_not_dependencies(self):
        for path in [ROOT/'replay.py',*sorted((ROOT/'src').glob('*.py'))]:
            text=path.read_text()
            for forbidden in ['/home/','/tmp/','article_targets.json','rice_final_eight_benchmarks/']:
                self.assertNotIn(forbidden,text)

    def test_output_requires_empty_directory(self):
        import replay
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'stale').write_text('stale')
            with self.assertRaises(ValueError):replay.build(ROOT/'inputs',p)

if __name__=='__main__':unittest.main()
