"""Offline article replay from non-identifying same-model group statistics.

This module uses only the Python standard library. It cannot fit or load a model.
The inputs contain no outcomes, row forecasts, genotype IDs, or trial identifiers.
Group labels are release-local surrogate integers; their sole use is to keep
historical held-out cells together when averaging within an original trial.
"""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

METHODS = ("level_only", "same_level_ridge", "primary", "training_median",
           "median_ridge", "median_residual", "marker_ridge")
INTEGER_FIELDS = ("trial", "fold", "year", "entries", "genotypes")
FLOAT_FIELDS = ("rho", "cmae", "prediction_sd", "observed_sd", "sse",
                "bias_squared", "residual_variance", "correct_pair")


def mean(values):
    values = [v for v in values if v is not None]
    return math.fsum(values) / len(values) if values else None


def load(input_dir):
    """Verify and decode immutable aggregate inputs; reject corruption or loss."""
    root = Path(input_dir)
    manifest = json.loads((root / "residual_manifest.json").read_text())
    p = root / "residual_cells.csv.gz"
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest["input_sha256"]:
        raise ValueError("Residual group-statistic checksum mismatch")
    with gzip.open(p, "rt", newline="") as stream:
        cells = list(csv.DictReader(stream))
    if len(cells) != manifest["records"]:
        raise ValueError("Residual group-statistic record count mismatch")
    keys = set()
    for r in cells:
        for key in INTEGER_FIELDS:
            r[key] = int(r[key])
        for key in FLOAT_FIELDS:
            r[key] = None if r[key] in ("", "NA") else float(r[key])
            if r[key] is not None and not math.isfinite(r[key]):
                raise ValueError("Nonfinite group statistic")
        key = tuple(r[k] for k in ("scope", "evaluation", "trial", "fold", "method"))
        if key in keys:
            raise ValueError("Duplicate group statistic")
        keys.add(key)
        if r["entries"] < 1 or r["genotypes"] < 1:
            raise ValueError("Empty group")
        mse = r["sse"] / r["entries"]
        if abs(mse - r["bias_squared"] - r["residual_variance"]) > 1e-9:
            raise ValueError("Group MSE decomposition fails")
        if r["entries"] == 1 and abs(r["cmae"]) > 1e-12:
            raise ValueError("Singleton centered error is not zero")
    for evaluation, expected_n, expected_trials, expected_groups in (("G3", 676, 127, 127), ("G2", 5634, 574, 2229)):
        rosters = []
        for method in METHODS:
            rows = select(cells, evaluation, method)
            if (sum(r["entries"] for r in rows), len({r["trial"] for r in rows}), len(rows)) != (expected_n, expected_trials, expected_groups):
                raise ValueError("Incomplete residual method support")
            rosters.append({(r["trial"], r["fold"], r["entries"], r["genotypes"]) for r in rows})
        if any(s != rosters[0] for s in rosters[1:]):
            raise ValueError("Incompatible residual method support")
    return cells


def select(cells, evaluation, method, scope="all", fold=None, year=None, omit_year=None, minimum_genotypes=None, exact_genotypes=None):
    return [r for r in cells if r["evaluation"] == evaluation and r["method"] == method
            and r["scope"] == scope and (fold is None or r["fold"] == fold)
            and (year is None or r["year"] == year)
            and (omit_year is None or r["year"] != omit_year)
            and (minimum_genotypes is None or r["genotypes"] >= minimum_genotypes)
            and (exact_genotypes is None or r["genotypes"] == exact_genotypes)]


def aggregate(rows):
    """Match archived equal-trial scoring, retaining within-trial cell weights.

    Correlations use defined cells only, then defined trials only. Centered MAE
    and standard deviations give cells equal weight inside each original trial.
    RMSE is computed from all held-out entry errors inside each original trial
    before averaging trials; it is not sqrt(mean trial MSE). Bias-squared and
    residual variance use cell-size weights inside each original trial.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r["trial"]].append(r)
    out = defaultdict(list)
    for group in groups.values():
        n = sum(r["entries"] for r in group)
        for key in ("rho", "cmae", "prediction_sd", "observed_sd"):
            out[key].append(mean([r[key] for r in group]))
        for key in ("bias_squared", "residual_variance"):
            out[key].append(math.fsum(r["entries"] * r[key] for r in group) / n)
        out["rmse"].append(math.sqrt(math.fsum(r["sse"] for r in group) / n))
    result = {key: mean(vals) for key, vals in out.items()}
    result.update(entries=sum(r["entries"] for r in rows), trials=len(groups), groups=len(rows),
                  singletons=sum(r["entries"] == 1 for r in rows),
                  ranked=sum(r["rho"] is not None for r in rows),
                  correct_pairs=sum(r["correct_pair"] or 0 for r in rows))
    return result


def contrast(a, b):
    """Centered-minus-raw rho; raw-minus-centered cMAE on common support."""
    aa = {(r["trial"], r["fold"]): r for r in a}
    bb = {(r["trial"], r["fold"]): r for r in b}
    if aa.keys() != bb.keys():
        raise ValueError("Unpaired contrast support")
    trial_rho, trial_cmae = defaultdict(list), defaultdict(list)
    for key, x in aa.items():
        y = bb[key]
        trial_cmae[key[0]].append(x["cmae"] - y["cmae"])
        if x["rho"] is not None and y["rho"] is not None:
            trial_rho[key[0]].append(y["rho"] - x["rho"])
    return mean([mean(x) for x in trial_rho.values()]), mean([mean(x) for x in trial_cmae.values()])


def write_csv(path, columns, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["NA" if v is None else format(v, ".17g") if isinstance(v, float) else v for v in row])


def build(input_dir, output_dir):
    """Generate Tables 5/6/7/10/14, raw-control fragments 11/12, and figure series."""
    cells = load(input_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    get = lambda evaluation, method, **kwargs: select(cells, evaluation, method, **kwargs)
    score = lambda evaluation, method, **kwargs: aggregate(get(evaluation, method, **kwargs))
    t5 = []
    for evaluation, label in (("G3", "Later years"), ("G2", "Historical")):
        for response, method in (("None", "level_only"), ("Raw", "same_level_ridge"), ("Centered", "primary")):
            r = score(evaluation, method)
            t5.append([label, response, r["rho"], r["cmae"], r["prediction_sd"], r["observed_sd"]])
    write_csv(out / "table_05.csv", ["evaluation", "response", "rho", "cmae", "prediction_sd", "observed_sd"], t5)
    t6, drho, dc = [], [], []
    for year in (2017, 2018, 2019, 2020):
        raw, primary, level = [get("G3", m, year=year) for m in ("same_level_ridge", "primary", "level_only")]
        d_rho, d_cmae = contrast(raw, primary)
        omitted = contrast(get("G3", "same_level_ridge", omit_year=year), get("G3", "primary", omit_year=year))
        r = aggregate(primary)
        t6.append([year, r["trials"], r["ranked"], d_rho, d_cmae, aggregate(level)["cmae"] - r["cmae"], *omitted])
        drho.append(d_rho); dc.append(d_cmae)
    write_csv(out / "table_06.csv", ["year", "trials", "ranked", "delta_rho", "delta_cmae", "delta_vs_level", "omit_delta_rho", "omit_delta_cmae"], t6)
    t7 = []
    for fold in range(1, 6):
        raw, primary = [get("G2", m, fold=fold) for m in ("same_level_ridge", "primary")]
        a, b = aggregate(raw), aggregate(primary)
        t7.append([fold, b["groups"], b["singletons"], b["ranked"], a["rho"], b["rho"], a["cmae"], b["cmae"]])
        d_rho, d_cmae = contrast(raw, primary)
        drho.append(d_rho); dc.append(d_cmae)
    write_csv(out / "table_07.csv", ["fold", "groups", "singletons", "ranked", "rho_raw", "rho_centered", "cmae_raw", "cmae_centered"], t7)
    all_raw, all_primary = score("G3", "same_level_ridge"), score("G3", "primary")
    rank_den = (all_primary["rho"] - all_raw["rho"]) * all_primary["ranked"]
    cmae_den = (all_raw["cmae"] - all_primary["cmae"]) * all_primary["trials"]
    t10 = []
    for label, filters in (("Two lines", {"exact_genotypes": 2}), ("Three or more", {"minimum_genotypes": 3})):
        a, b = [score("G3", m, **filters) for m in ("same_level_ridge", "primary")]
        t10.append([label, b["trials"], a["rho"], b["rho"], 100 * b["ranked"] * (b["rho"] - a["rho"]) / rank_den,
                    a["cmae"], b["cmae"], 100 * b["trials"] * (a["cmae"] - b["cmae"]) / cmae_den])
    write_csv(out / "table_10.csv", ["group", "trials", "rho_raw", "rho_centered", "rank_gain_share_pct", "cmae_raw", "cmae_centered", "cmae_gain_share_pct"], t10)
    a, b = [score(e, "same_level_ridge", minimum_genotypes=3) for e in ("G3", "G2")]
    pairs = score("G3", "same_level_ridge", exact_genotypes=2)
    write_csv(out / "table_11_matched_raw.csv", ["method", "correct_of_18", "later_rho", "later_cmae", "historical_rho", "historical_cmae"],
              [["Raw ridge", int(pairs["correct_pairs"]), a["rho"], a["cmae"], b["rho"], b["cmae"]]])
    reduced = score("G3", "same_level_ridge", scope="omit_focal_line")
    write_csv(out / "table_12_matched_raw.csv", ["method", "reduced_rho", "change_rho", "reduced_cmae", "change_cmae"],
              [["Raw ridge", reduced["rho"], reduced["rho"] - all_raw["rho"], reduced["cmae"], reduced["cmae"] - all_raw["cmae"]]])
    t14 = []
    for level, deviation, method in (("Field model", "None", "level_only"), ("Field model", "Raw", "same_level_ridge"), ("Field model", "Centered", "primary"),
            ("Median", "None", "training_median"), ("Median", "Raw", "median_ridge"), ("Median", "Centered", "median_residual"), ("Own mean", "Raw", "marker_ridge")):
        row = [level, deviation]
        for evaluation in ("G3", "G2"):
            r = score(evaluation, method)
            row.extend([r["rmse"], r["bias_squared"], r["residual_variance"]])
        t14.append(row)
    write_csv(out / "table_14.csv", ["level", "deviation", "later_rmse", "later_mean_squared_error", "later_within_variance", "historical_rmse", "historical_mean_squared_error", "historical_within_variance"], t14)
    figures = {"drho": drho, "dc": dc, "means": [], "var": []}
    for evaluation in ("G3", "G2"):
        for method in ("level_only", "same_level_ridge", "primary"):
            r = score(evaluation, method)
            figures["means"].append(r["bias_squared"])
            figures["var"].append(r["residual_variance"])
    (out / "residual_figure_data.json").write_text(json.dumps(figures, indent=2, allow_nan=False) + "\n")
    return figures


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    build(args.input_dir, args.output_dir)
