"""Auditable algebra; no estimator construction, fitting, or prediction here."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io import require

A = ["yield_rel", "yield_rank", "height_cm", "heading_days"]
W = ["flower21_daily_range_mean_c", "flower21_night_temp_mean_c", "flower21_rain_mm",
     "flower21_rainy_days", "flower21_rh_max_pct", "flower21_rh_mean_pct",
     "flower21_temp_max_c", "flower21_temp_mean_c", "flower21_temp_min_c", "flower21_temp_sd_c"]
PCS = [f"PC{i:02d}" for i in range(1, 17)]
HGB_PARAMS = dict(loss="squared_error", learning_rate=.05, max_iter=150,
                  max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.,
                  early_stopping=False, random_state=17)
MAIN_SPLITS = ["G3"] + [f"G2_F{i}" for i in range(1, 6)]


def row_weights(frame: pd.DataFrame) -> np.ndarray:
    n = frame.groupby("trial_id").row_id.transform("size").to_numpy(float)
    return len(frame) / (frame.trial_id.nunique() * n)


def response_by_genotype(frame: pd.DataFrame, y, genotype_order, centered: bool):
    data = frame[["row_id", "trial_id", "entry_id"]].copy()
    data["y"] = np.asarray(y, dtype=float)
    data["weight"] = row_weights(frame)
    data["response"] = data.y - data.groupby("trial_id").y.transform("mean") if centered else data.y
    data["weighted_response"] = data.weight * data.response
    if centered:
        require(data.groupby("trial_id").response.sum().abs().max() < 1e-9,
                "Training residuals do not sum to zero within retained trials")
    grouped = data.groupby("entry_id")[["weight", "weighted_response"]].sum().loc[genotype_order]
    response = (grouped.weighted_response / grouped.weight).to_numpy(float)
    weights = (grouped.weight / grouped.weight.mean()).to_numpy(float)
    return response, weights


def kernel_system(kernel, genotype_response, genotype_weight):
    """Assemble lambda=1 weighted kernel-ridge equations, with free intercept."""
    n = len(genotype_response)
    system = np.ones((n + 1, n + 1), dtype=np.float64)
    system[:n, :n] = kernel + np.diag(1 / np.asarray(genotype_weight))
    system[-1, -1] = 0
    return system, np.r_[genotype_response, 0.]


def reconstruct(trials, field_forecast, genomic_score):
    d = pd.DataFrame({"trial": np.asarray(trials), "a": field_forecast, "q": genomic_score})
    level = d.groupby("trial").a.transform("mean").to_numpy()
    qmean = d.groupby("trial").q.transform("mean").to_numpy()
    return level + np.asarray(genomic_score) - qmean, level, qmean


def weighted_median(y, weights) -> float:
    y, weights = np.asarray(y), np.asarray(weights)
    order = np.argsort(y, kind="stable")
    return float(y[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]])
