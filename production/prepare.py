"""Source/cohort construction without PCA or estimator fitting.

The public-source route is a documented, unexecuted reconstruction. Exact article
identity checks are mandatory; a failed check is a reconstruction blocker, not an
invitation to replace the article's cohort or re-tune a model.
"""

from __future__ import annotations

import hashlib
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .algebra import A, W
from .io import CONTRACTS, checked_files, digest, read_json, require, sha256, write_json


def public_candidates(raw: Path) -> tuple[pd.DataFrame, dict]:
    phen = pd.read_csv(raw / "Phenotypes.txt", sep=r"\s+", na_values="NA")
    trials = pd.read_csv(raw / "Trials.txt", sep=r"\s+", na_values="NA")
    text = (raw / "Lines.txt").read_text().splitlines()
    lines = pd.DataFrame([s.split()[:4] + [" ".join(s.split()[4:-2])] + s.split()[-2:]
                          for s in text[1:]], columns=text[0].split()).replace("NA", pd.NA)
    keys = ["YEAR", "TRIAL", "LOCATION"]
    require((len(phen), len(trials), len(lines)) == (91636, 996, 20628), "Unexpected official source counts")
    require(not trials.duplicated(keys).any() and not lines.LINE_ID.duplicated().any(), "Ambiguous source join")
    duplicate_count = int(phen.duplicated().sum())
    phen = phen.drop_duplicates(keep="first").copy()
    phen = phen.merge(trials[keys], on=keys, how="left", validate="many_to_one", indicator=True)
    require(phen._merge.eq("both").all(), "Phenotype trial not found")
    require(phen.LINE_ID.isin(lines.LINE_ID).all(), "Phenotype line not found")
    phen["gy"] = phen.GY.where(np.isfinite(phen.GY) & phen.GY.gt(0))
    phen["hr"] = phen.PHR.where(np.isfinite(phen.PHR) & phen.PHR.between(0, 100))
    phen["trial_id"] = ["__".join(str(v).replace(" ", "_") for v in ("UY", y, s, t))
                         for y, s, t in zip(phen.YEAR, phen.LOCATION, phen.TRIAL)]
    phen["row_id"] = phen.trial_id + "__" + phen.LINE_ID
    # Individual Series.mean matches the original candidate loop; groupby.mean
    # uses a different summation algorithm and must not replace it here.
    records = []
    for rid, group in phen.groupby("row_id", sort=True):
        first = group.iloc[0]
        records.append({"row_id": rid, "trial_id": first.trial_id, "entry_id": first.LINE_ID,
                        "year": int(first.YEAR), "grain_yield": group.gy.mean(),
                        "head_rice_pct": group.hr.mean(), "height_cm": group.PH.mean(),
                        "heading_days": group.DTF.mean()})
    frame = pd.DataFrame(records).sort_values(["year", "trial_id", "row_id"], kind="stable")
    # The upstream release wrote and re-read candidate means before computing
    # full-field relative yield/rank. Recreate this default CSV boundary first.
    frame = pd.read_csv(StringIO(frame.to_csv(index=False)))
    valid = np.isfinite(frame.grain_yield) & frame.grain_yield.gt(0)
    field = frame.loc[valid]
    frame["yield_rel"] = np.nan
    frame["yield_rank"] = np.nan
    frame.loc[valid, "yield_rel"] = field.grain_yield / field.groupby("trial_id").grain_yield.transform("mean")
    frame.loc[valid, "yield_rank"] = field.groupby("trial_id").grain_yield.rank(method="average", pct=True)
    paired = valid & np.isfinite(frame.head_rice_pct) & frame.head_rice_pct.between(0, 100)
    frame["paired"] = paired
    eligible = paired & frame.groupby("trial_id").paired.transform("sum").ge(10) & frame.year.le(2020)
    frame = frame.loc[eligible].drop(columns="paired").copy()
    # linkage.py wrote all numerical fields with %.12g; investigate.py used the
    # default pandas float parser when loading those CSVs.
    frame = pd.read_csv(StringIO(frame.to_csv(index=False, float_format="%.12g")))
    flow = {"source_plot_rows": 91636, "exact_duplicate_rows_removed": duplicate_count,
            "paired_rows": len(frame), "field_complete_rows": int(frame[A].notna().all(axis=1).sum())}
    return frame, flow


def parse_markers(raw: Path):
    names, rows = [], []
    with (raw / "GenomicInformation.txt").open("rb") as stream:
        header = next(stream).split()
        require(header == [b"LINE_ID", b"GENOMIC_INFORMATION"], "Unexpected marker header")
        for line in stream:
            fields = line.strip().split()
            require(len(fields) == 2, "Malformed genotype record")
            name, codes = fields
            numeric = np.frombuffer(codes, dtype=np.uint8) - 48
            require(len(numeric) == 61260 and np.isin(numeric, [0, 1, 2]).all(), "Invalid marker codes")
            names.append(name.decode())
            rows.append(numeric)
    require(len(names) == len(set(names)) == 965, "Unexpected source genotype identities")
    metadata = pd.read_csv(raw / "SNPs.txt", sep=r"\s+")
    require(len(metadata) == 61260 and metadata.SNP_ID.is_unique
            and not metadata.duplicated(["CHROMOSOME", "POSITION"]).any(), "Invalid SNP order/metadata")
    return names, np.asarray(rows, dtype=np.uint8)


def make_rosters(frame: pd.DataFrame, profiles: dict) -> dict:
    historical = frame.loc[frame.year.le(2016)].copy()
    later = frame.loc[frame.year.between(2017, 2020)]
    historical["profile"] = historical.entry_id.map(profiles)
    size = historical.groupby("profile").size()
    stable = sorted(size.index)
    tie = dict(zip(stable, np.random.default_rng(17).permutation(len(stable))))
    ordered = sorted(stable, key=lambda profile: (-size[profile], tie[profile]))
    load = np.zeros(5, dtype=int)
    assignment = {}
    for profile in ordered:
        fold = int(np.argmin(load))
        assignment[profile] = fold + 1
        load[fold] += int(size[profile])
    historical["fold"] = historical.profile.map(assignment)
    rosters = {"G1": {"train": historical.row_id.tolist(), "test": later.row_id.tolist()}}
    for fold in range(1, 6):
        rosters[f"G2_F{fold}"] = {"train": historical.loc[historical.fold.ne(fold), "row_id"].tolist(),
                                 "test": historical.loc[historical.fold.eq(fold), "row_id"].tolist()}
    later_profiles = set(later.entry_id.map(profiles))
    purged = historical.loc[~historical.profile.isin(later_profiles)]
    rosters["G3"] = {"train": purged.row_id.tolist(), "test": later.row_id.tolist()}
    if set(W + ["flower21_complete", "flower21_timing"]) <= set(frame):
        weather = (frame[A + W].notna().all(axis=1) & frame.flower21_complete.eq(True)
                   & frame.flower21_timing.isin(["preharvest_complete", "provisional_harvest_unknown_or_invalid"]))
        allowed = set(frame.loc[weather, "row_id"])
        rosters["G5"] = {arm: [rid for rid in ids if rid in allowed] for arm, ids in rosters["G3"].items()}
    return rosters


def assert_contract(frame: pd.DataFrame, targets: pd.Series, rosters: dict, flow: dict | None = None):
    article = read_json(CONTRACTS / "article_inputs.json")
    if flow is not None:
        for key in ["paired_rows", "field_complete_rows"]:
            require(flow[key] == article["expected_flow"][key], f"Public-source reconstruction count differs: {key}")
    require(len(frame) == 6310 and frame.trial_id.nunique() == 701 and frame.entry_id.nunique() == 936,
            "Genotyped complete-field cohort differs from article")
    for split, roster in rosters.items():
        expected = article["splits"][split]
        for arm in ["train", "test"]:
            rows = roster[arm]
            selected = frame.loc[rows]
            require(digest(rows) == expected[f"{arm}_ids_sha256"], f"Article row order/membership mismatch: {split}/{arm}")
            require(hashlib.sha256(selected[A].to_numpy(float).tobytes()).hexdigest() == expected[f"{arm}_A_sha256"],
                    f"Article field values mismatch: {split}/{arm}; inspect documented CSV precision boundaries")
            if split == "G5":
                require(hashlib.sha256(selected[W].to_numpy(float).tobytes()).hexdigest() == expected[f"{arm}_W_sha256"],
                        f"Archived weather differs: {split}/{arm}")
        require(digest(targets.loc[roster["train"]].to_numpy(float)) == expected["train_y_sha256"],
                f"Article training response mismatch: {split}")
        require(not set(roster["train"]) & set(roster["test"]), f"Row overlap in {split}")
        if split != "G1" and not split.startswith("G7"):
            require(not set(frame.loc[roster["train"], "entry_id"]) & set(frame.loc[roster["test"], "entry_id"]),
                    f"GID leakage in {split}")


def prepare(raw: Path, output: Path, verified_cache: Path | None = None) -> None:
    require(not (output / "prepared_manifest.json").exists(), "Use a new preparation directory; existing inputs are not overwritten")
    sources = read_json(CONTRACTS / "sources.json")
    checks = checked_files(raw, sources["files"])
    require(all(x["passed"] for x in checks), "Missing or altered official input; run preflight for details")
    names, markers = parse_markers(raw)
    flow = None
    if verified_cache is None:
        candidates, flow = public_candidates(raw)
        candidates = candidates.loc[candidates[A].notna().all(axis=1) & candidates.entry_id.isin(names)].copy()
        targets = candidates.set_index("row_id").head_rice_pct
        frame = candidates.drop(columns="head_rice_pct").set_index("row_id", drop=False)
        mode = "public_source_reconstruction"
    else:
        expected = read_json(CONTRACTS / "article_inputs.json")["verified_intermediates"]
        require(all(x["passed"] for x in checked_files(verified_cache, expected)), "Intermediate hash mismatch")
        source = pd.read_parquet(verified_cache / "features.parquet")
        columns = ["row_id", "trial_id", "entry_id", "year"] + A + W + ["flower21_complete", "flower21_timing"]
        frame = source[columns].set_index("row_id", drop=False)
        targets = pd.read_parquet(verified_cache / "targets.parquet").set_index("row_id").head_rice_pct
        mode = "hash_verified_article_intermediates"
    require(frame.row_id.is_unique and targets.index.is_unique, "Duplicate candidate identities")
    require(set(frame.row_id) == set(targets.index), "Feature/response identity mismatch")
    marker_ids = sorted(frame.entry_id.unique())
    position = {name: i for i, name in enumerate(names)}
    selected_markers = markers[[position[name] for name in marker_ids]]
    profiles = {name: hashlib.sha256(row.tobytes()).hexdigest() for name, row in zip(marker_ids, selected_markers)}
    rosters = make_rosters(frame, profiles)
    from .sensitivity import add_g7_rosters

    add_g7_rosters(frame, rosters)
    try:
        assert_contract(frame, targets, rosters, flow)
    except ValueError as error:
        write_json(output / "preparation_blocker.json", {"status": "blocked", "mode": mode,
                   "reason": str(error), "fits": 0, "PCA_operations": 0,
                   "next_step": "Audit source preparation/serialization; do not bypass the article contract."})
        raise
    frame.reset_index(drop=True).to_parquet(output / "features.parquet", index=False)
    targets.loc[frame.row_id].rename("head_rice_pct").rename_axis("row_id").reset_index().to_parquet(output / "targets.parquet", index=False)
    np.save(output / "markers.npy", selected_markers, allow_pickle=False)
    write_json(output / "marker_ids.json", marker_ids)
    write_json(output / "rosters.json", rosters)
    paths = ["features.parquet", "targets.parquet", "markers.npy", "marker_ids.json", "rosters.json"]
    manifest = {"schema": 1, "mode": mode, "article_contract_passed": True, "flow": flow,
                "contract_sha256": sha256(CONTRACTS / "article_inputs.json"),
                "source_hashes": {x["file"]: x["sha256"] for x in checks},
                "weather_available": "G5" in rosters, "fits": 0, "PCA_operations": 0,
                "files": {name: {"sha256": sha256(output / name)} for name in paths}}
    write_json(output / "prepared_manifest.json", manifest)
