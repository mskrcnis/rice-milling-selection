"""Explicit future fitting. Imported only after the CLI's --allow-training gate."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .algebra import A, HGB_PARAMS, MAIN_SPLITS, PCS, W, kernel_system, reconstruct
from .algebra import response_by_genotype, row_weights, weighted_median
from .io import CONTRACTS, digest, environment_check, read_json, require, sha256, verify_prepared, write_json


def array_hash(array) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def save_packet(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def training_labels(prepared: Path, ids):
    # Read only a split's retained training rows. No fitting routine is given a
    # held-out outcome vector or computes an evaluation metric.
    data = pd.read_parquet(prepared / "targets.parquet", filters=[("row_id", "in", ids)])
    require(data.row_id.is_unique and set(data.row_id) == set(ids), "Split training-label support mismatch")
    y = data.set_index("row_id").loc[ids, "head_rice_pct"].to_numpy(float)
    require(np.isfinite(y).all() and ((y >= 0) & (y <= 100)).all(), "Invalid training HR")
    return y


def cell(output: Path, identity: str, inputs: dict, function):
    """Resume completed, hash-valid work; never silently retry a started fit."""
    receipt_path = output / "receipts" / (identity + ".json")
    fingerprint = digest(inputs)
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        require(receipt["identity"] == fingerprint, "Existing cell has different inputs: " + identity)
        require(receipt["status"] == "complete", "Prior cell started/failed; inspect it and choose a new output directory: " + identity)
        for name, expected in receipt["files"].items():
            require(sha256(output / name) == expected, "Cached artifact changed: " + name)
        return receipt
    started = time.time()
    receipt = {"cell": identity, "identity": fingerprint, "inputs": inputs,
               "status": "started", "started_at": started}
    write_json(receipt_path, receipt)
    try:
        paths, details = function()
        receipt.update(status="complete", seconds=time.time() - started, details=details,
                       files={str(path.relative_to(output)): sha256(path) for path in paths})
        write_json(receipt_path, receipt)
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), seconds=time.time() - started)
        write_json(receipt_path, receipt)
        raise
    return receipt


def preprocessing(prepared, output, train, test, split, manifest):
    training_gids = sorted(train.entry_id.unique())
    evaluation_gids = sorted(test.entry_id.unique())
    ordered = training_gids + sorted(set(evaluation_gids) - set(training_gids))
    # G7 N shares every training profile with G1 and therefore reuses its PCA.
    identity = "preprocess_" + digest(training_gids)[:20]
    path = output / "cache" / (identity + ".npz")
    inputs = {"training_gids": digest(training_gids), "evaluation_gids": digest(evaluation_gids),
              "markers": manifest["files"]["markers.npy"]["sha256"], "seed": 17, "components": 16,
              "production_code": production_code_hash(),
              "source_moments": "nanmean/nanstd" if split == "G1" or split.startswith("G7N") else "mean/std"}

    def fit_pca():
        from sklearn.decomposition import PCA
        import joblib

        marker_ids = read_json(prepared / "marker_ids.json")
        position = {name: i for i, name in enumerate(marker_ids)}
        raw = np.load(prepared / "markers.npy", mmap_mode="r", allow_pickle=False)
        train_raw = np.asarray(raw[[position[gid] for gid in training_gids]], dtype=np.float32)
        if inputs["source_moments"] == "nanmean/nanstd":
            mean, scale = np.nanmean(train_raw, axis=0), np.nanstd(train_raw, axis=0)
        else:
            mean, scale = np.mean(train_raw, axis=0), np.std(train_raw, axis=0)
        keep = np.isfinite(mean) & np.isfinite(scale) & (scale > 0)
        z = (np.asarray(raw[[position[gid] for gid in ordered]][:, keep], dtype=np.float32) - mean[keep]) / scale[keep]
        require(np.isfinite(z).all() and int(keep.sum()) == 61260, "Unexpected standardized source markers")
        model = PCA(n_components=16, svd_solver="randomized", random_state=17)
        with threadpool_limits(8):
            model.fit(z[:len(training_gids)])
            pc = model.transform(z)
        save_packet(path, standardized=z, pcs=pc, ordered=np.asarray(ordered),
                    training_gids=np.asarray(training_gids), mean=mean, scale=scale, keep=keep)
        model_path = output / "models" / (identity + ".joblib")
        model_path.parent.mkdir(exist_ok=True)
        joblib.dump(model, model_path)
        return [path, model_path], {"training_genotypes": len(training_gids), "retained_markers": int(keep.sum()),
                                    "components": 16, "variance_explained": float(model.explained_variance_ratio_.sum()),
                                    "new_imputations": 0, "training_distinct_GIDs_weighted_equally": True}

    receipt = cell(output, identity, inputs, fit_pca)
    with np.load(path, allow_pickle=False) as stored:
        result = {key: stored[key] for key in stored.files}
    result["receipt_identity"] = receipt["identity"]
    return result


def design(frame, pre, weather=False):
    positions = {gid: i for i, gid in enumerate(pre["ordered"].tolist())}
    pc = pre["pcs"][[positions[gid] for gid in frame.entry_id]]
    pieces = [frame[A].to_numpy(float), np.asarray(pc, dtype=float)]
    if weather:
        pieces.append(frame[W].to_numpy(float))
    return np.column_stack(pieces)


def check_design(split, data):
    expected = read_json(CONTRACTS / "article_inputs.json")
    row_spec = expected["splits"][split]
    for arm in ["train", "test"]:
        require(digest(data[f"{arm}_ids"]) == row_spec[f"{arm}_ids_sha256"], "Roster changed before fitting")
    require(digest(data["y"]) == row_spec["train_y_sha256"], "Training response changed")
    if split in expected["designs"]:
        spec = expected["designs"][split]
        require(array_hash(data["x"]) == spec["train_matrix_sha256"] and array_hash(data["xt"]) == spec["test_matrix_sha256"],
                "Reconstructed PCA/field design differs from the archived design; no downstream learner was fitted")


def fit_hgb(x, y, weight, xt, constrained=False):
    from sklearn.ensemble import HistGradientBoostingRegressor

    params = dict(HGB_PARAMS)
    if constrained:
        params["interaction_cst"] = [list(range(20)), list(range(4)) + list(range(20, 30))]
    model = HistGradientBoostingRegressor(**params)
    with threadpool_limits(8):
        model.fit(x, y, sample_weight=weight)
        prediction = model.predict(xt)
    if constrained:
        for stage in model._predictors:
            for tree in stage:
                def visit(index, used):
                    node = tree.nodes[index]
                    if node["is_leaf"]:
                        require(not (set(range(4, 20)) & used and set(range(20, 30)) & used), "G/W tree path violates constraint")
                        return
                    nxt = used | {int(node["feature_idx"])}
                    visit(int(node["left"]), nxt)
                    visit(int(node["right"]), nxt)
                visit(0, set())
    return prediction, {"parameters": model.get_params(), "weighting": "N/(T*n_trial)", "clipped": False}


def fit_marker_scores(train, test, y, pre, output, split):
    ordered = pre["ordered"].tolist()
    tg = pre["training_gids"].tolist()
    test_gids = sorted(test.entry_id.unique())
    position = {gid: i for i, gid in enumerate(ordered)}
    test_index = [position[gid] for gid in test_gids]
    z, ng = pre["standardized"], len(tg)
    m = z.shape[1]
    kernel, test_kernel = np.zeros((ng, ng)), np.zeros((len(test_gids), ng))
    with threadpool_limits(8):
        for begin in range(0, m, 4096):
            a = np.asarray(z[:ng, begin:begin + 4096], dtype=np.float64)
            b = np.asarray(z[test_index, begin:begin + 4096], dtype=np.float64)
            kernel += a @ a.T
            test_kernel += b @ a.T
        kernel /= m
        test_kernel /= m
        predictions, details = {}, {}
        for name, centered in [("residual", True), ("raw", False)]:
            response, wg = response_by_genotype(train, y, tg, centered)
            system, rhs = kernel_system(kernel, response, wg)
            solution = np.linalg.solve(system, rhs)
            maximum = float(np.max(np.abs(system @ solution - rhs)))
            relative = float(np.linalg.norm(system @ solution - rhs) / max(np.linalg.norm(rhs), 1.))
            require(maximum < 1e-8 and relative < 1e-12 and abs(solution[:-1].sum()) < 1e-8,
                    "Kernel system diagnostic failed")
            gid_score = solution[-1] + test_kernel @ solution[:-1]
            mapping = dict(zip(test_gids, gid_score))
            predictions[name] = test.entry_id.map(mapping).to_numpy(float)
            path = output / "models" / (split + "__marker_" + name + ".npz")
            save_packet(path, coefficients=solution, training_genotypes=np.asarray(tg),
                        test_genotypes=np.asarray(test_gids), test_scores=gid_score,
                        genotype_weight=wg, genotype_response=response)
            details[name] = {"lambda": 1., "intercept_penalized": False, "max_equation_error": maximum,
                             "relative_equation_error": relative, "genotype_weights_sha256": digest(wg),
                             "response_sha256": digest(response)}
    return predictions, details


def emit(output, split, method, row_ids, values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    require(len(values) == len(row_ids) and np.isfinite(values).all(), "Invalid forecast output")
    path = output / "predictions" / (split + "__" + method + ".npz")
    save_packet(path, row_id=np.asarray(row_ids, dtype=str), prediction=values)
    return path


def fit_main_split(prepared, output, split, train, test, y, pre, data, source_hash):
    from .benchmarks import fit_tabular

    weights = row_weights(train)
    base_identity = {"split": split, "source": source_hash, "design": array_hash(data["x"]),
                     "test_design": array_hash(data["xt"]), "response": digest(y), "code": production_code_hash()}
    for method in ["hgb_A", "hgb_AG", "mlp", "extra_trees", "random_forest", "tabm"]:
        def work(method=method):
            if method.startswith("hgb"):
                width = 4 if method == "hgb_A" else 20
                values, details = fit_hgb(data["x"][:, :width], y, weights, data["xt"][:, :width])
            else:
                values, details = fit_tabular(method, data)
            return [emit(output, split, method, test.row_id, values)], details
        cell(output, split + "__" + method, {**base_identity, "method": method}, work)

    def controls():
        scores, details = fit_marker_scores(train, test, y, pre, output, split)
        with np.load(output / "predictions" / (split + "__hgb_A.npz"), allow_pickle=False) as saved:
            field_prediction = saved["prediction"]
        primary, level, residual_mean = reconstruct(test.trial_id, field_prediction, scores["residual"])
        same_level, _, raw_mean = reconstruct(test.trial_id, field_prediction, scores["raw"])
        median = weighted_median(y, weights)
        outputs = {"primary": primary, "same_level_ridge": same_level, "level_only": level,
                   "median_residual": median + scores["residual"] - residual_mean,
                   "median_ridge": median + scores["raw"] - raw_mean, "marker_ridge": scores["raw"],
                   "training_median": np.repeat(median, len(test)),
                   "training_mean": np.repeat(np.average(y, weights=weights), len(test))}
        paths = [emit(output, split, method, test.row_id, values) for method, values in outputs.items()]
        paths += [output / "models" / (split + "__marker_" + kind + ".npz") for kind in ["raw", "residual"]]
        return paths, {"kernel_solutions": details, "row_weights_sha256": digest(weights),
                       "test_reconstruction_group": "trial_id within held-out split", "clipped": False}
    cell(output, split + "__marker_and_controls", {**base_identity, "method": "marker_and_controls"}, controls)


def production_code_hash():
    return digest({path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))})


def run(prepared: Path, output: Path, suite: str, splits=None, design_dir: Path | None = None):
    environment = environment_check("missing" if suite == "missing" else "core")
    require(environment["passed"], "Recorded environment mismatch; run fit-free preflight for details")
    manifest = verify_prepared(prepared)
    source_hash = sha256(prepared / "prepared_manifest.json")
    if suite == "missing":
        require(design_dir is not None, "Missing suite needs --design-dir from the core fit")
        return run_missing(prepared, output, design_dir, splits or MAIN_SPLITS, source_hash)
    rosters = read_json(prepared / "rosters.json")
    frame = pd.read_parquet(prepared / "features.parquet").set_index("row_id", drop=False)
    allowed = MAIN_SPLITS if suite == "main" else ["G1", "G3"] + [f"G7{kind}_{seed}" for seed in [17, 29, 43] for kind in ["N", "T"]] if suite == "g7" else ["G5"]
    selected = splits or allowed
    require(set(selected) <= set(allowed) and len(selected) == len(set(selected)), "Invalid/repeated split selection")
    require(all(split in rosters for split in selected), "G5 requires the hash-verified archived weather intermediate; public weather rebuilding is not implemented")
    write_json(output / ("run_" + suite + ".json"), {"suite": suite, "splits": selected, "source": source_hash,
               "environment": environment, "production_code_sha256": production_code_hash(),
               "executed_by_future_user": True, "no_evaluation_metrics_computed": True})
    designs = read_json(output / "design_manifest.json") if (output / "design_manifest.json").exists() else {"source": source_hash, "files": {}}
    require(designs["source"] == source_hash, "Output directory belongs to different prepared data")
    for split in selected:
        roster = rosters[split]
        train, test = frame.loc[roster["train"]], frame.loc[roster["test"]]
        y = training_labels(prepared, roster["train"])
        pre = preprocessing(prepared, output, train, test, split, manifest)
        x, xt = design(train, pre), design(test, pre)
        data = {"x": x, "xt": xt, "y": y,
                "w": 1 / train.groupby("trial_id").row_id.transform("size").to_numpy(float),
                "trial_id": train.trial_id.to_numpy(str), "train_ids": train.row_id.to_numpy(str), "test_ids": test.row_id.to_numpy(str)}
        check_design(split, data)
        path = output / "cache" / ("design_" + split + ".npz")
        if not path.exists():
            save_packet(path, **data)
        else:
            require(designs["files"].get(str(path.relative_to(output))) == sha256(path), "Existing design not sealed")
        designs["files"][str(path.relative_to(output))] = sha256(path)
        write_json(output / "design_manifest.json", designs)
        if suite == "main":
            fit_main_split(prepared, output, split, train, test, y, pre, data, source_hash)
        else:
            methods = ["hgb_A", "hgb_AG"] if suite == "g7" else ["hgb_A", "hgb_AG", "hgb_AW", "hgb_AGW", "hgb_AGW_constrained"]
            for method in methods:
                def work(method=method):
                    columns = [train[A].to_numpy(float)]
                    test_columns = [test[A].to_numpy(float)]
                    if "G" in method:
                        columns.append(x[:, 4:])
                        test_columns.append(xt[:, 4:])
                    if "W" in method:
                        columns.append(train[W].to_numpy(float))
                        test_columns.append(test[W].to_numpy(float))
                    values, details = fit_hgb(np.column_stack(columns), y, row_weights(train),
                                             np.column_stack(test_columns), method.endswith("constrained"))
                    return [emit(output, split, method, test.row_id, values)], details
                cell(output, split + "__" + method, {"split": split, "method": method, "source": source_hash,
                     "training_ids": digest(roster["train"]), "production_code": production_code_hash()}, work)


def run_missing(prepared, output, design_dir, splits, source_hash):
    from .benchmarks import fit_tabular

    require(set(splits) <= set(MAIN_SPLITS) and len(splits) == len(set(splits)), "Invalid missing-suite splits")
    manifest = read_json(design_dir / "design_manifest.json")
    require(manifest["source"] == source_hash, "Core design/source mismatch")
    for split in splits:
        relative = "cache/design_" + split + ".npz"
        path = design_dir / relative
        require(manifest["files"].get(relative) == sha256(path), "Core design changed")
        with np.load(path, allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        check_design(split, data)
        # Cross-environment fitting cannot replace or recompute the PCs.
        for method in ["realmlp", "xrfm"]:
            def work(method=method):
                values, details = fit_tabular(method, data)
                return [emit(output, split, method, data["test_ids"], values)], details
            cell(output, split + "__" + method, {"split": split, "method": method, "source": source_hash,
                 "design_sha256": sha256(path), "production_code": production_code_hash()}, work)
