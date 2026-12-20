"""Load the checksum-locked derived archive; retain its row order for benchmarks."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from registry import PROGRAMS, SOURCE_COUNTS, TARGET_COUNTS

SOURCE_SHA256 = "588230dc81b48d6f2135cb035712b0629b5e5f9ca89ed80deb8ad7c1629f9cbb"
FEATURES = ["yield_rel", "yield_rank"]
Y = "head_rice_pct"


def read_data(archive):
    archive = Path(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original Rice_Milling_Datasets.zip")
    with ZipFile(archive) as zipped:
        paths = sorted(p for p in zipped.namelist() if p.startswith("Rice_Milling_Datasets/data/") and p.endswith(".csv"))
        assert len(paths) == 6
        data = pd.concat([pd.read_csv(zipped.open(p), float_precision="round_trip") for p in paths], ignore_index=True)
    assert len(data) == 38269 and data.trial_id.nunique() == 1044 and data.row_id.is_unique
    assert np.isfinite(data[FEATURES + [Y]]).all().all() and data[Y].between(0, 100).all()
    targets = {p: data[data.program == p.lower()].copy() for p in PROGRAMS}
    targets["Mississippi"] = data[data.split == "mississippi_external"].copy()
    training = targets.copy()
    training["Uruguay"] = data[data.split.isin(["initial_training", "development"])].copy()
    targets["Uruguay"] = data[data.split == "uruguay_temporal"].copy()
    for program in PROGRAMS:
        assert (training[program].trial_id.nunique(), len(training[program])) == SOURCE_COUNTS[program]
        assert (targets[program].trial_id.nunique(), len(targets[program])) == TARGET_COUNTS[program]
    return training, targets


def macro_mae(rows, predictions):
    predictions = np.asarray(predictions, dtype=float)
    assert predictions.shape == (len(rows),) and np.isfinite(predictions).all()
    errors = pd.Series(np.abs(predictions - rows[Y].to_numpy()), index=rows.index)
    return float(errors.groupby(rows.trial_id).mean().mean())


class FeatureTransform:
    """Source-only row-weighted imputation and standardization for the joint model."""
    def fit(self, frame):
        values = frame[FEATURES].to_numpy(dtype=float)
        self.medians = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in values.T])
        filled = np.where(np.isfinite(values), values, self.medians)
        self.mean = filled.mean(0)
        self.scale = filled.std(0)
        self.scale[self.scale < 1e-8] = 1.
        return self

    def transform(self, frame):
        values = frame[FEATURES].to_numpy(dtype=float)
        return ((np.where(np.isfinite(values), values, self.medians) - self.mean) / self.scale).astype(np.float32)
