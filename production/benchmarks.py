"""The completed seven tabular recipes, without search or legacy orchestration.

HGB is fitted by fit.py. This module contains the six additional learners.
RealMLP and xRFM intentionally use ordinary rows; the other four retain the
recorded trial weighting. No function in this module runs on import.
"""

from __future__ import annotations

import random
import warnings

import numpy as np

from .io import require


def fit_tabular(method: str, data: dict):
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    x, xt, y, w = [data[key] for key in ["x", "xt", "y", "w"]]
    groups = data["trial_id"]
    require(x.shape[1] == xt.shape[1] == 20, "Tabular recipes require four fields plus 16 PCs")
    require(np.isfinite(x).all() and np.isfinite(xt).all() and np.isfinite(y).all(), "Nonfinite tabular input")
    random.seed(17)
    np.random.seed(17)
    details = {"method": method, "seed": 17, "threads": 1, "outer_validation_used": False}
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if method == "mlp":
            from sklearn.neural_network import MLPRegressor

            scaler = StandardScaler().fit(x, sample_weight=w)
            center = np.average(y, weights=w)
            scale = np.sqrt(np.average((y - center) ** 2, weights=w))
            require(scale > 0, "Zero training target scale")
            model = MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", solver="lbfgs",
                                 alpha=.01 * w.sum(), max_iter=2000, tol=1e-6, random_state=17)
            model.fit(scaler.transform(x), (y - center) / scale, sample_weight=w)
            prediction = center + scale * model.predict(scaler.transform(xt))
            details.update(parameters=model.get_params(), iterations=int(model.n_iter_), weighting="1/n_trial")
        elif method in {"extra_trees", "random_forest"}:
            from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

            cls = ExtraTreesRegressor if method == "extra_trees" else RandomForestRegressor
            model = cls(n_estimators=150, min_samples_leaf=5, random_state=17, n_jobs=1)
            model.fit(x, y, sample_weight=w / w.mean())
            prediction = model.predict(xt)
            details.update(parameters=model.get_params(), weighting="mean-one 1/n_trial")
        elif method == "tabm":
            import torch
            from tabm import TabM

            torch.set_num_threads(1)
            # The original adapter was a new process for each cell. A single
            # interpreter may set inter-op threads only before its first work.
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
            torch.manual_seed(17)
            scaler = StandardScaler().fit(x, sample_weight=w)
            center = np.average(y, weights=w)
            scale = np.sqrt(np.average((y - center) ** 2, weights=w))
            require(scale > 0, "Zero training target scale")
            xx = torch.tensor(scaler.transform(x), dtype=torch.float32)
            yy = torch.tensor((y - center) / scale, dtype=torch.float32)
            ww = torch.tensor(w, dtype=torch.float32)
            model = TabM.make(n_num_features=20, d_out=1, n_blocks=2, d_block=64, k=16, dropout=.1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
            batches = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
            rng = np.random.default_rng(17)
            steps = exposures = short = 0
            while steps < 138:
                order = rng.permutation(len(batches))
                for start in range(0, len(order), 32):
                    batch = order[start:start + 32]
                    take = np.concatenate([batches[i] for i in batch])
                    optimizer.zero_grad(set_to_none=True)
                    out = model(xx[take]).squeeze(-1)
                    require(out.shape == (len(take), 16), "Unexpected TabM ensemble shape")
                    loss = (ww[take] * (out - yy[take, None]).square().mean(dim=1)).sum() / len(batch)
                    require(bool(torch.isfinite(loss)), "Nonfinite TabM loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    steps += 1
                    exposures += len(batch)
                    short += int(len(batch) < 32)
                    if steps == 138:
                        break
            model.eval()
            with torch.inference_mode():
                # Keep the original test-side float32 cast *before* scaling.
                test = torch.tensor(scaler.transform(xt.astype(np.float32)), dtype=torch.float32)
                mean = torch.cat([model(chunk).squeeze(-1).mean(dim=1) for chunk in test.split(512)])
                prediction = center + scale * mean.numpy().astype(np.float64)
            details.update(steps=steps, trial_exposures=exposures, short_batches=short,
                           weighting="whole-trial memberwise MSE, 32 trials per update")
        elif method == "realmlp":
            import torch
            from pytabkit import RealMLP_TD_Regressor

            torch.set_num_threads(1)
            torch.manual_seed(17)
            model = RealMLP_TD_Regressor(random_state=17, n_threads=1, device="cpu", val_fraction=0.,
                                        n_epochs=256, batch_size=256, n_cv=1, n_refit=0)
            model.fit(x.astype(np.float32), y.astype(np.float32))
            prediction = model.predict(xt.astype(np.float32))
            details.update(weighting="ordinary rows", validation_fraction=0., epochs=256, batch_size=256)
        elif method == "xrfm":
            import torch
            from sklearn.model_selection import GroupShuffleSplit
            from xrfm import xRFM

            torch.set_num_threads(1)
            torch.manual_seed(17)

            class BoundedXrfm(xRFM):
                def _get_agop_on_subset(self, X, y, time_limit_s=None):
                    return super()._get_agop_on_subset(X, y, subset_size=1024, time_limit_s=time_limit_s)

            i, j = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=17).split(x, groups=groups))
            require(set(groups[i]).isdisjoint(groups[j]), "xRFM inner trial overlap")
            xx, yy = x.astype(np.float32), y.astype(np.float32)
            scaler = StandardScaler().fit(xx[i])
            center, scale = yy[i].mean(), yy[i].std()
            require(scale > 0, "Zero xRFM inner-training target scale")
            target = (yy - center) / scale
            model = BoundedXrfm(device="cpu", max_leaf_size=1024, n_trees=1, n_threads=1, random_state=17,
                                tuning_metric="mae", refill_size=0, verbose=False)
            model.fit(scaler.transform(xx[i]), target[i], scaler.transform(xx[j]), target[j])
            prediction = center + scale * np.asarray(model.predict(scaler.transform(xt.astype(np.float32)))).reshape(-1)
            details.update(weighting="ordinary rows", inner_fit_rows=len(i), inner_validation_rows=len(j),
                           inner_fit_trials=len(set(groups[i])), inner_validation_trials=len(set(groups[j])),
                           inner_fit_ids=data["train_ids"][i].tolist(), inner_validation_ids=data["train_ids"][j].tolist(),
                           agop_subset_size=1024, max_leaf_size=1024, outer_refit=False)
        else:
            raise ValueError("Unknown archived learner: " + method)
        details["warnings"] = [{"category": item.category.__name__, "message": str(item.message)} for item in caught]
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    require(len(prediction) == len(xt) and np.isfinite(prediction).all(), "Invalid forecast")
    if method in {"mlp", "tabm", "realmlp", "xrfm"}:
        details.update(clip_below=int((prediction < 0).sum()), clip_above=int((prediction > 100).sum()))
        prediction = prediction.clip(0, 100)
    else:
        details["clipped"] = False
    return prediction, details
