"""Eight archived comparator recipes. Fitting occurs only when called explicitly."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from registry import BENCHMARKS
from .data import FEATURES, Y


def fit_benchmark(method, rows, seed):
    if method not in BENCHMARKS:
        raise ValueError(method)
    weights = 1.0 / rows.groupby("trial_id").row_id.transform("size").to_numpy()
    x, y = rows[FEATURES].to_numpy(), rows[Y].to_numpy()
    if method == "Mean":
        center = np.average(y, weights=weights)
        return lambda values: np.full(len(values), center), {}
    if method == "MLP":
        scaler = StandardScaler().fit(x, sample_weight=weights)
        center = np.average(y, weights=weights)
        scale = np.sqrt(np.average((y - center)**2, weights=weights))
        model = MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", solver="lbfgs",
                             alpha=0.01 * weights.sum(), max_iter=2000, tol=1e-6, random_state=seed)
        model.fit(scaler.transform(x), (y - center) / scale, sample_weight=weights)
        return lambda values: np.clip(center + scale * model.predict(scaler.transform(values)), 0, 100), {}
    if method in ("Extra trees", "Random forest", "HGB squared"):
        forest = dict(n_estimators=150, min_samples_leaf=5, random_state=seed, n_jobs=1)
        if method == "HGB squared":
            model = HistGradientBoostingRegressor(loss="squared_error", max_iter=100, learning_rate=.05,
                                                 max_leaf_nodes=15, min_samples_leaf=20,
                                                 early_stopping=False, random_state=seed)
        else:
            cls = ExtraTreesRegressor if method == "Extra trees" else RandomForestRegressor
            model = cls(**forest)
        model.fit(x, y, sample_weight=weights / weights.mean())
        return model.predict, {}
    if method == "TabM":
        from .tabm_model import fit_tabm
        predict, metadata = fit_tabm(rows, seed)
    elif method == "xRFM":
        from .xrfm_model import fit_xrfm
        predict, metadata = fit_xrfm(rows, seed)
    else:
        from pytabkit import RealMLP_TD_Regressor
        model = RealMLP_TD_Regressor(random_state=seed, n_threads=1, device="cpu", val_fraction=0.,
                                    n_epochs=256, batch_size=256, n_cv=1, n_refit=0)
        model.fit(x.astype(np.float32), y.astype(np.float32))
        predict, metadata = model.predict, {}
    # The original recent-method forecast driver supplied float32 target features.
    return lambda values: np.asarray(predict(np.asarray(values, dtype=np.float32))).reshape(-1).astype(np.float64).clip(0, 100), metadata
