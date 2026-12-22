"""Offline, standard-library replay of article diagnostic tables.

Inputs are anonymous aggregate sufficient statistics and archived metadata facts.
This module neither reads manuscript targets nor imports a research checkout.
It cannot fit a model, reconstruct markers, or make individual predictions.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "rice-genomic-diagnostic-aggregates-v1"
INPUTS = (
    "split_facts.json", "similarity_pca_facts.json", "effective_settings.json",
    "group_support.json", "sampling_diagnostics.json", "exposure_diagnostics.json",
    "weather_diagnostics.json", "source_provenance.json",
)
SPLITS = ("G3", "G2_F1", "G2_F2", "G2_F3", "G2_F4", "G2_F5")
TABLE_COLUMNS = {
    "table_01.csv": ["split", "train_entries", "train_trials", "train_lines", "test_entries", "test_trials", "test_lines"],
    "table_02.csv": ["split", "lines", "closest_mean", "closest_min", "closest_max", "nearest5_mean", "pc16_variance_pct"],
    "table_03.csv": ["method", "parameter", "value"],
    "table_04.csv": ["quantity", "historical", "later"],
    "table_15.csv": ["design", "seed", "entries", "trials", "lines", "shared", "delta_rho", "delta_rho_ge3", "delta_cmae"],
    "table_16.csv": ["lines", "design", "field_rho", "field_pc_rho", "field_cmae", "field_pc_cmae"],
    "table_17.csv": ["inputs", "variables", "rho", "cmae", "rmse", "r2"],
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    def reject(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def _load(input_dir):
    manifest = _json(input_dir / "input_manifest.json")
    if manifest.get("schema") != SCHEMA or set(manifest.get("files", {})) != set(INPUTS):
        raise ValueError("Wrong diagnostic input manifest schema or file set")
    for name, expected in manifest["files"].items():
        if sha256(input_dir / name) != expected:
            raise ValueError("Immutable diagnostic input changed: " + name)
    return {name: _json(input_dir / name) for name in INPUTS}, manifest


def _unique(records, key):
    result = {r[key]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate aggregate key: " + key)
    return result


def _mean(total, count):
    return total / count if count else None


def _complete_mean(values):
    # An unavailable draw is not silently removed from the three-draw average.
    return None if not values or any(x is None for x in values) else math.fsum(values) / len(values)


def _paired(rows, minimum_lines=0):
    rows = [r for r in rows if r["distinct_lines"] >= minimum_lines]
    groups = sum(r["groups"] for r in rows)
    ranks = sum(r["paired_rank_groups"] for r in rows)
    sums = {key: math.fsum(r[key] for r in rows) for key in (
        "field_cmae_sum", "pc_cmae_sum", "field_rho_sum", "pc_rho_sum")}
    return {
        "groups": groups, "rank_groups": ranks,
        "field_cmae": _mean(sums["field_cmae_sum"], groups),
        "pc_cmae": _mean(sums["pc_cmae_sum"], groups),
        "field_rho": _mean(sums["field_rho_sum"], ranks),
        "pc_rho": _mean(sums["pc_rho_sum"], ranks),
        "delta_rho": _mean(sums["pc_rho_sum"]-sums["field_rho_sum"], ranks),
        "delta_cmae": _mean(sums["field_cmae_sum"]-sums["pc_cmae_sum"], groups),
    }


def _split_tables(data):
    facts = _unique(data["split_facts.json"]["splits"], "split")
    similarity = _unique(data["similarity_pca_facts.json"]["splits"], "split")
    first, second = [], []
    for index, split in enumerate(SPLITS):
        label = "Later years" if split == "G3" else f"Historical fold {index}"
        first.append([label, *(facts[split][k] for k in TABLE_COLUMNS["table_01.csv"][1:])])
        r = similarity[split]
        if r["profiles"] <= 0 or r["pc_components"] != 16:
            raise ValueError("Unexpected profile/PCA support")
        second.append(["Later years" if split == "G3" else f"Fold {index}", r["profiles"],
            r["closest_sum"] / r["profiles"], r["closest_min"], r["closest_max"],
            r["nearest5_sum"] / r["profiles"], r["pc_variance_fraction"] * 100])
    return first, second


def _settings(data):
    record = data["effective_settings.json"]
    p = record["parameters"]
    penalties = [Decimal(str(x["alpha"])) / Decimal(str(x["training_weight_sum"]))
                 for x in record["mlp_penalties"]]
    if len(penalties) != len(SPLITS) or len(set(penalties)) != 1:
        raise ValueError("MLP penalty multiplier differs between effective recipes")
    rows = [["MLP", "hidden_widths", "-".join(map(str, p["mlp"]["hidden_layer_sizes"]))]]
    rows.extend(["MLP", k, p["mlp"][k]] for k in ["activation", "solver", "max_iter", "tol"])
    rows.append(["MLP", "penalty_multiplier", str(penalties[0])])
    for label, source in [("Extra Trees", "extra_trees"), ("Random forest", "random_forest")]:
        rows.extend([label, k, p[source][k]] for k in ["n_estimators", "min_samples_leaf"])
    rows.extend(["HGB", k, p["hgb"][k]] for k in ["max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"])
    rows.append(["HGB", "early_stopping", str(p["hgb"]["early_stopping"]).lower()])
    for label, source, keys in [
        ("TabM", "tabm", [("blocks", "n_blocks"), ("width", "d_block"), ("members", "k"), ("dropout", "dropout"), ("batch_trials", "trial_batch"), ("optimizer", "optimizer"), ("updates", "updates"), ("learning_rate", "lr"), ("weight_decay", "weight_decay")]),
        ("RealMLP-TD", "realmlp", [("epochs", "n_epochs"), ("batch_size", "batch_size"), ("training_splits", "n_cv"), ("validation_holdout", "val_fraction"), ("refit", "n_refit")]),
        ("xRFM", "xrfm", [("trees", "n_trees"), ("leaf_size_limit", "max_leaf_size"), ("gradient_subset", "agop_subset"), ("validation_trial_fraction", "inner_validation_fraction")]),
    ]:
        for displayed, source_key in keys:
            value = p[source][source_key]
            if source == "realmlp" and displayed in ["validation_holdout", "refit"]:
                value = str(value > 0).lower()
            rows.append([label, displayed, value])
    return rows


def _support(data):
    values = []
    for label in ["historical", "later"]:
        r = data["group_support.json"]["evaluations"][label]
        g = r["groups"]
        values.append([
            sum(x["entries"] * x["count"] for x in g), r["original_trials"],
            sum(x["count"] for x in g), sum(x["count"] for x in g if x["entries"] == 1),
            sum(x["count"] for x in g if x["rank_defined"]), r["rank_contributing_trials"],
            sum(x["count"] for x in g if x["distinct_lines"] >= 3),
            sum(x["entries"] * x["count"] for x in g if x["distinct_lines"] >= 3),
            r["large_group_original_trials"],
        ])
    labels = ["Entries", "Original trials", "Comparison groups", "Groups with one entry",
              "Groups with defined rank correlation", "Original trials contributing to rank correlation",
              "Groups with at least three genotypes", "Entries in these groups", "Original trials in these groups"]
    return [[name, h, l] for name, h, l in zip(labels, *values)]


def _sampling(data):
    d = data["sampling_diagnostics.json"]
    designs = _unique(d["designs"], "split")
    seeds = d["sampling_seeds"]
    rows = []
    for label, split, seed in [("Full history", "G1", None)] + [
        (label, f"{prefix}_{s}", s) for label, prefix in [("Count matched", "G7N"), ("Trial quotas", "G7T")] for s in seeds
    ] + [("Disjoint", "G3", None)]:
        r = designs[split]
        bins = [b for b in d["group_bins"] if b["split"] == split]
        metrics, large = _paired(bins), _paired(bins, minimum_lines=3)
        rows.append([label, seed, r["training_entries"], r["training_trials"], r["training_lines"],
                     r["shared_lines"], metrics["delta_rho"], large["delta_rho"], metrics["delta_cmae"]])
    return rows


def _exposure(data):
    d = data["exposure_diagnostics.json"]
    rows = []
    for label, group in [("Retained", "retained"), ("Excluded", "excluded"), ("New", "naturally_unseen")]:
        for design, stage in [("Full", "G1"), ("Count matched", "G7N"), ("Quotas", "G7T"), ("Disjoint", "G3")]:
            summaries = []
            for seed in d["sampling_seeds"]:
                bins = [b for b in d["group_bins"] if b["exposure_group"] == group and b["stage"] == stage and b["sampling_seed"] == seed]
                if not bins:
                    raise ValueError("Missing exposure draw")
                summaries.append(_paired(bins))
            rows.append([label, design, *(_complete_mean([s[k] for s in summaries])
                         for k in ["field_rho", "pc_rho", "field_cmae", "pc_cmae"])])
    return rows


def _weather(data):
    d = data["weather_diagnostics.json"]
    models, moments = _unique(d["models"], "method"), _unique(d["pooled_moments"], "method")
    rows = []
    for label, method in [("Field", "hgb_A"), ("Field + PCs", "hgb_AG"), ("Field + weather", "hgb_AW"),
                          ("All, unrestricted", "hgb_AGW"), ("All, restricted", "hgb_AGW_constrained")]:
        bins = [b for b in d["group_bins"] if b["method"] == method]
        groups = sum(b["groups"] for b in bins)
        ranks = sum(b["rank_groups"] for b in bins)
        moments_row = moments[method]
        sst = moments_row["pooled_observed_centered_sum_squares"]
        rows.append([label, len(models[method]["features"]),
            _mean(math.fsum(b["rho_sum"] for b in bins), ranks),
            _mean(math.fsum(b["cmae_sum"] for b in bins), groups),
            _mean(math.fsum(b["rmse_sum"] for b in bins), groups),
            1 - moments_row["pooled_error_sum_squares"] / sst if sst else None])
    return rows


def _cell(value):
    if value is None:
        return "NA"
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite replay result")
    return str(value)


def build(input_dir, output_dir):
    """Write only Tables 1–4 and 15–17 plus a deterministic replay receipt.

    All reductions are offline. Tables 1 and 3 project privately verified roster
    and parameter metadata; PCA variance remains an archived receipt fact.
    Tables 4 and 15–17 reduce anonymous count/sum bins, not raw observations.
    """
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if input_dir == output_dir:
        raise ValueError("Output must be separate from immutable inputs")
    data, manifest = _load(input_dir)
    first, second = _split_tables(data)
    outputs = {"table_01.csv": first, "table_02.csv": second,
               "table_03.csv": _settings(data), "table_04.csv": _support(data),
               "table_15.csv": _sampling(data), "table_16.csv": _exposure(data),
               "table_17.csv": _weather(data)}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        with (output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(TABLE_COLUMNS[name])
            writer.writerows([_cell(x) for x in row] for row in rows)
    receipt = {
        "schema": "rice-genomic-diagnostic-replay-v1", "input_manifest_sha256": sha256(input_dir / "input_manifest.json"),
        "inputs": manifest["files"], "outputs": {name: sha256(output_dir / name) for name in outputs},
        "table_rows": {name: len(rows) for name, rows in outputs.items()},
        "verification_boundaries": {name: d["verification_boundary"] for name, d in data.items() if "verification_boundary" in d},
        "execution": {"new_fits": 0, "new_inference": 0, "model_loads": 0, "pca_fits": 0, "network": 0},
    }
    (output_dir / "diagnostics_replay_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.input_dir, args.output_dir)
    print(json.dumps({"tables": len(result["outputs"]), "rows": sum(result["table_rows"].values()), "fits": 0}))
