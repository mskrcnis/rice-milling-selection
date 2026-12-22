"""Identifier-only G7 sampling, retaining source row order and exact quotas."""

from __future__ import annotations

import numpy as np

from .io import require


def sample_g7(historical, purged, later_genotypes, seed):
    stable = sorted(historical.row_id)
    priority = dict(zip(stable, np.random.default_rng(seed).random(len(stable))))
    ranked = historical.assign(priority=historical.row_id.map(priority)).reset_index(drop=True).sort_values(["priority", "row_id"])
    reserved = set(ranked.drop_duplicates("entry_id").row_id)
    represented = set(historical.loc[list(reserved), "trial_id"])
    reserved.update(ranked.loc[~ranked.trial_id.isin(represented)].drop_duplicates("trial_id").row_id)
    require(len(reserved) <= 3479, "G7 N reservations exceed target count")
    selected = reserved | set(ranked.loc[~ranked.row_id.isin(reserved), "row_id"].iloc[:3479 - len(reserved)])
    n = historical.loc[historical.row_id.isin(selected)]
    require((len(n), n.entry_id.nunique(), n.trial_id.nunique()) == (3479, 928, 574), "G7 N coverage mismatch")

    recurring = set(historical.entry_id) & set(later_genotypes)
    quotas = purged.groupby("trial_id").size().to_dict()
    eligible = ranked.loc[ranked.trial_id.isin(quotas) & ranked.entry_id.isin(recurring)]
    candidates = sorted(eligible.entry_id.unique())
    slot_trial = [trial for trial in sorted(quotas) for _ in range(quotas[trial])]
    slots = {trial: [] for trial in quotas}
    for i, trial in enumerate(slot_trial):
        slots[trial].append(i)
    adjacency = {gid: [slot for trial in eligible.loc[eligible.entry_id.eq(gid)].drop_duplicates("trial_id").trial_id
                       for slot in slots[trial]] for gid in candidates}
    owner = {}

    def augment(gid, seen):
        for slot in adjacency[gid]:
            if slot in seen:
                continue
            seen.add(slot)
            if slot not in owner or augment(owner[slot], seen):
                owner[slot] = gid
                return True
        return False

    order = sorted(candidates, key=lambda gid: (float(eligible.loc[eligible.entry_id.eq(gid), "priority"].min()), gid))
    for gid in order:
        augment(gid, set())
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    rr, cc = [], []
    for i, gid in enumerate(candidates):
        rr.extend([i] * len(adjacency[gid]))
        cc.extend(adjacency[gid])
    graph = csr_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(len(candidates), len(slot_trial)))
    optimum = int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum()) if candidates else 0
    require(len(owner) == optimum, "G7 maximum-cardinality reservation mismatch")
    selected = set()
    for slot, gid in owner.items():
        selected.add(eligible.loc[eligible.entry_id.eq(gid) & eligible.trial_id.eq(slot_trial[slot]), "row_id"].iloc[0])
    for trial, quota in quotas.items():
        rows = ranked.loc[ranked.trial_id.eq(trial)]
        used = int(rows.row_id.isin(selected).sum())
        selected.update(rows.loc[~rows.row_id.isin(selected), "row_id"].iloc[:quota - used])
    t = historical.loc[historical.row_id.isin(selected)]
    require(t.groupby("trial_id").size().to_dict() == quotas and len(t) == 3479, "G7 T quota mismatch")
    require(t.groupby("year").size().to_dict() == purged.groupby("year").size().to_dict(), "G7 T year mismatch")
    require(len(set(t.entry_id) & recurring) == optimum, "G7 T overlap mismatch")
    return n.row_id.tolist(), t.row_id.tolist()


def add_g7_rosters(frame, rosters):
    historical, purged = frame.loc[rosters["G1"]["train"]], frame.loc[rosters["G3"]["train"]]
    later_genotypes = frame.loc[rosters["G1"]["test"], "entry_id"]
    for seed in [17, 29, 43]:
        n, t = sample_g7(historical, purged, later_genotypes, seed)
        for kind, ids in [("N", n), ("T", t)]:
            rosters[f"G7{kind}_{seed}"] = {"train": ids, "test": rosters["G1"]["test"]}
