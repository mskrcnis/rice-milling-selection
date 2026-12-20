"""Rebuild the selected tables offline, using only Python's standard library."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import fmean

from registry import (BENCHMARKS, EXPECTED, JOINT, METHODS, PROGRAMS, SEEDS,
                      SOURCE_MAX_YEAR, TARGET_COUNTS, TARGET_MIN_YEAR, TOLERANCE)

ROOT = Path(__file__).resolve().parent


def load_scores(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["source", "target", "trials", "entries", "later", "model", "seed", "mae_pp"]
        rows = list(reader)
    assert len(rows) == 620
    cells = {}
    for row in rows:
        source, target, method = row["source"], row["target"], row["model"]
        assert source in PROGRAMS and target in PROGRAMS and source != target
        assert method in METHODS
        assert (int(row["trials"]), int(row["entries"])) == TARGET_COUNTS[target]
        later = SOURCE_MAX_YEAR[source] < TARGET_MIN_YEAR[target]
        assert row["later"] == str(later)
        seed = int(row["seed"]) if row["seed"] else None
        assert seed is None if method == "Mean" else seed in SEEDS
        value = float(row["mae_pp"])
        assert math.isfinite(value) and 0 <= value <= 100
        key = (source, target, method)
        assert seed not in cells.setdefault(key, {})
        cells[key][seed] = value
    directions = [(s, t) for s in PROGRAMS for t in PROGRAMS if s != t]
    assert set(cells) == {(s, t, m) for s, t in directions for m in METHODS}
    for (_, _, method), values in cells.items():
        assert set(values) == ({None} if method == "Mean" else set(SEEDS))
    values = {key: fmean(cell.values()) for key, cell in cells.items()}
    assert len(values) == 220
    assert sum(len(v) for k, v in cells.items() if k[2] in JOINT) == 180
    assert sum(len(v) for k, v in cells.items() if k[2] in BENCHMARKS) == 440
    for method, expected in EXPECTED.items():
        observed = fmean(values[s, t, method] for s, t in directions)
        assert abs(observed - expected) <= 1e-8, (method, observed, expected)
    return cells, values, directions


def scopes(directions):
    return {
        "all_20": directions,
        "uruguay_target_4": [(s, t) for s, t in directions if t == "Uruguay"],
        "us_target_16": [(s, t) for s, t in directions if t != "Uruguay"],
        "later_harvest_7": [(s, t) for s, t in directions if SOURCE_MAX_YEAR[s] < TARGET_MIN_YEAR[t]],
        "uruguay_to_us_4": [(s, t) for s, t in directions if s == "Uruguay"],
        "us_to_uruguay_4": [(s, t) for s, t in directions if t == "Uruguay"],
        "us_to_us_12": [(s, t) for s, t in directions if s != "Uruguay" and t != "Uruguay"],
    }


def rank(value, others):
    """Midrank: strictly better outside tolerance, equal within tolerance."""
    better = sum(x < value - TOLERANCE for x in others)
    tied = sum(abs(x - value) <= TOLERANCE for x in others)
    return 1 + better + (tied - 1) / 2


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reconstruct(input_path, output):
    cells, values, directions = load_scores(input_path)
    output.mkdir(parents=True, exist_ok=True)
    direction_rows = []
    support = []
    for source, target in directions:
        for method in METHODS:
            value = values[source, target, method]
            others = [values[source, target, m] for m in METHODS]
            direction_rows.append(dict(source=source, target=target, model=method,
                                       mae_pp=value, rank=rank(value, others),
                                       first_place=value <= min(others) + TOLERANCE))
            support.append(dict(source=source, target=target, model=method,
                                seeds="" if method == "Mean" else "17|29|43",
                                score_records=len(cells[source, target, method]),
                                trials=TARGET_COUNTS[target][0], entries=TARGET_COUNTS[target][1]))
    write_csv(output / "directions.csv", list(direction_rows[0]), direction_rows)
    write_csv(output / "seed_support.csv", list(support[0]), support)
    for method in METHODS:
        matrix = [{"source": source, **{target: "" if source == target else values[source, target, method]
                   for target in PROGRAMS}} for source in PROGRAMS]
        slug = method.lower().replace(" ", "_").replace("-", "_")
        write_csv(output / f"matrix_{slug}.csv", ["source", *PROGRAMS], matrix)
    summaries, pairs = [], []
    for scope, pairs_in_scope in scopes(directions).items():
        assert len(pairs_in_scope) == int(scope.rsplit("_", 1)[1])
        for method in METHODS:
            ranks = [rank(values[s, t, method], [values[s, t, m] for m in METHODS]) for s, t in pairs_in_scope]
            summaries.append(dict(scope=scope, model=method, directions=len(pairs_in_scope),
                                  mae_pp=fmean(values[s, t, method] for s, t in pairs_in_scope),
                                  mean_rank=fmean(ranks),
                                  first_places=sum(values[s, t, method] <= min(values[s, t, m] for m in METHODS) + TOLERANCE
                                                   for s, t in pairs_in_scope)))
        for left, right in itertools.combinations(METHODS, 2):
            differences = [values[s, t, left] - values[s, t, right] for s, t in pairs_in_scope]
            pairs.append(dict(scope=scope, left=left, right=right, directions=len(pairs_in_scope),
                              left_minus_right_pp=fmean(differences),
                              left_wins=sum(x < -TOLERANCE for x in differences),
                              ties=sum(abs(x) <= TOLERANCE for x in differences),
                              left_losses=sum(x > TOLERANCE for x in differences)))
    write_csv(output / "summaries.csv", list(summaries[0]), summaries)
    write_csv(output / "paired_comparisons.csv", list(pairs[0]), pairs)
    result = dict(passed=True, methods=11, benchmarks=8, directions=20,
                  score_records=620, joint_records=180, benchmark_records=440,
                  method_direction_averages=220, later_directions=7,
                  training_starts=0, optimizer_steps=0, inference_calls=0,
                  evidence_level="stored seed-direction score aggregation",
                  input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest())
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "data/seed_scores.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.scores, args.output), sort_keys=True))
