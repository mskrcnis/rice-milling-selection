"""xRFM using a whole-trial source validation split, with a CPU memory cap."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from xrfm import xRFM
from .data import FEATURES, Y


class BoundedXrfm(xRFM):
    def _get_agop_on_subset(self, X, y, time_limit_s=None):
        return super()._get_agop_on_subset(
            X, y, subset_size=1024, time_limit_s=time_limit_s
        )


def fit_xrfm(rows, seed):
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    i, j = next(split.split(rows, groups=rows.trial_id))
    assert set(rows.iloc[i].trial_id).isdisjoint(rows.iloc[j].trial_id)
    x = rows[FEATURES].to_numpy(dtype=np.float32)
    y = rows[Y].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(x[i])
    center = y[i].mean()
    scale = y[i].std()
    target = (y-center)/scale
    model = BoundedXrfm(
        device="cpu", max_leaf_size=1024, n_trees=1, n_threads=1,
        random_state=seed, tuning_metric="mae", refill_size=0, verbose=False,
    )
    model.fit(scaler.transform(x[i]), target[i], scaler.transform(x[j]), target[j])

    def predict(values):
        return center + scale * np.asarray(model.predict(scaler.transform(values))).reshape(-1)

    return predict, dict(
        fit_rows=len(i), val_rows=len(j), fit_trials=rows.iloc[i].trial_id.nunique(),
        val_ids=rows.iloc[j].trial_id.unique().astype(str), root_type=model.trees[0]["type"]
    )
