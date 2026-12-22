"""Static and arithmetic checks only: deliberately no estimator/PCA execution."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class StaticTests(unittest.TestCase):
    def test_all_modules_parse_without_execution(self):
        for path in (ROOT / "production").glob("*.py"):
            ast.parse(path.read_text(), filename=path.name)

    def test_no_private_absolute_paths_or_legacy_imports(self):
        for path in (ROOT / "production").rglob("*"):
            if not path.is_file() or path.parent.name == "tests":
                continue
            text = path.read_text()
            self.assertNotIn("/home/", text)
            self.assertNotIn("/tmp/rice_", text)
            if path.suffix == ".py":
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse((node.module or "").startswith("rice_"))

    def test_import_is_standard_library_only(self):
        code = "import sys; import production.__main__; assert not {'numpy','pandas','sklearn','torch'} & set(sys.modules)"
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)

    def test_training_gate_before_numerical_import_or_output(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / "must_not_exist"
            code = ("import sys; from production.__main__ import main\n"
                    "try:\n main(['fit','--prepared-dir','absent','--output-dir'," + repr(str(output)) + "])\n"
                    "except ValueError as e:\n assert '--allow-training' in str(e)\n"
                    "else:\n raise AssertionError('missing training gate')\n"
                    "assert not {'numpy','pandas','sklearn','torch'} & set(sys.modules)\n")
            subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)
            self.assertFalse(output.exists())

    def test_preflight_uses_metadata_and_hashes_only(self):
        code = ("import sys; from production.io import preflight\n"
                "r=preflight(None,None,'core')\n"
                "assert r['fits']==r['PCA_operations']==r['prediction_calls']==0\n"
                "assert not {'numpy','pandas','sklearn','torch'} & set(sys.modules)\n")
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)

    def test_source_contract_and_six_split_counts(self):
        sources = json.loads((ROOT / "production/contracts/sources.json").read_text())
        self.assertEqual(sources["doi"], "10.5061/dryad.x69p8czn8")
        self.assertEqual(len(sources["files"]), 6)
        for source in sources["files"].values():
            self.assertEqual(len(source["sha256"]), 64)
            self.assertGreater(source["bytes"], 0)
        article = json.loads((ROOT / "production/contracts/article_inputs.json").read_text())
        self.assertEqual(sum(article["splits"][f"G2_F{i}"]["test_rows"] for i in range(1, 6)), 5634)
        self.assertEqual(sum(article["splits"][f"G2_F{i}"]["test_trials"] for i in range(1, 6)), 2229)
        self.assertEqual(article["splits"]["G3"]["train_rows"], 3479)
        self.assertEqual(article["splits"]["G3"]["test_rows"], 676)

    def test_environment_separation(self):
        env = json.loads((ROOT / "production/contracts/environments.json").read_text())
        self.assertNotEqual(env["core"]["packages"]["numpy"], env["missing"]["packages"]["numpy"])
        self.assertNotEqual(env["core"]["packages"]["torch"], env["missing"]["packages"]["torch"])


class AlgebraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import pandas as pd
        from production import algebra

        cls.np, cls.pd, cls.algebra = np, pd, algebra

    def fixture(self):
        return self.pd.DataFrame({"row_id": ["r1", "r2", "r3", "r4"],
                                  "trial_id": ["a", "a", "a", "b"],
                                  "entry_id": ["x", "y", "z", "x"]})

    def test_trial_weights_and_singleton_residual(self):
        frame = self.fixture()
        weights = self.algebra.row_weights(frame)
        self.np.testing.assert_allclose(weights, [2/3, 2/3, 2/3, 2])
        self.assertAlmostEqual(weights.mean(), 1.)
        response, wg = self.algebra.response_by_genotype(frame, [10., 20., 30., 50.], ["x", "y", "z"], True)
        self.np.testing.assert_allclose(response, [-2.5, 0., 10.])
        self.np.testing.assert_allclose(wg, [2., .5, .5])

    def test_raw_control_changes_only_response(self):
        frame = self.fixture()
        residual, w1 = self.algebra.response_by_genotype(frame, [10., 20., 30., 50.], ["x", "y", "z"], True)
        raw, w2 = self.algebra.response_by_genotype(frame, [10., 20., 30., 50.], ["x", "y", "z"], False)
        self.np.testing.assert_array_equal(w1, w2)
        self.np.testing.assert_allclose(raw, [40., 20., 30.])
        self.assertFalse(self.np.array_equal(raw, residual))

    def test_unpenalized_intercept_system_assembly_no_solve(self):
        system, rhs = self.algebra.kernel_system(self.np.eye(2), [1., -1.], [2., .5])
        self.np.testing.assert_allclose(system, [[1.5, 0., 1.], [0., 3., 1.], [1., 1., 0.]])
        self.np.testing.assert_allclose(rhs, [1., -1., 0.])

    def test_common_cell_level_and_offset_invariance(self):
        trials = ["a", "a", "b"]
        prediction, level, _ = self.algebra.reconstruct(trials, [40., 60., 70.], [1., 5., 99.])
        self.np.testing.assert_allclose(prediction, [48., 52., 70.])
        shifted, _, _ = self.algebra.reconstruct(trials, [40., 60., 70.], [11., 15., -1.])
        self.np.testing.assert_allclose(prediction, shifted)
        self.np.testing.assert_allclose(level, [50., 50., 70.])

    def test_weighted_median_left_crossing_and_constant(self):
        self.assertEqual(self.algebra.weighted_median([30., 10., 20.], [1., 1., 2.]), 20.)
        self.assertEqual(self.algebra.weighted_median([10., 20.], [1., 1.]), 10.)


if __name__ == "__main__":
    unittest.main()
