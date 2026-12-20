"""Compact TabM using complete-trial mini-batches and 138 AdamW updates."""
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from tabm import TabM

from .data import FEATURES, Y


def fit_tabm(rows, seed):
    sizes = rows.groupby("trial_id").row_id.transform("size").to_numpy()
    trial_weights = 1.0 / sizes
    groups = list(rows.groupby("trial_id", sort=True).indices.values())
    scaler = StandardScaler().fit(rows[FEATURES].to_numpy(), sample_weight=trial_weights)
    x = torch.tensor(scaler.transform(rows[FEATURES].to_numpy()), dtype=torch.float32)
    recovery = rows[Y].to_numpy()
    center = np.average(recovery, weights=trial_weights)
    scale = np.sqrt(np.average((recovery - center)**2, weights=trial_weights))
    y = torch.tensor((recovery-center)/scale, dtype=torch.float32)
    w = torch.tensor(trial_weights, dtype=torch.float32)
    model = TabM.make(n_num_features=2, d_out=1, n_blocks=2, d_block=64, k=16, dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0003)
    rng = np.random.default_rng(seed)
    steps = 0
    exposures = 0
    while steps < 138:
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 32):
            batch = order[start:start+32]
            take = np.concatenate([groups[i] for i in batch])
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x[take]).squeeze(-1)
            assert outputs.shape == (len(take), 16)
            errors = (outputs - y[take, None]).square().mean(dim=1)
            loss = (w[take] * errors).sum() / len(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            exposures += len(batch)
            if steps == 138:
                break

    model.eval()
    @torch.inference_mode()
    def predict(values):
        features = torch.tensor(scaler.transform(values), dtype=torch.float32)
        outputs = [model(chunk).squeeze(-1).mean(dim=1) for chunk in features.split(512)]
        return center + scale * torch.cat(outputs).numpy().astype(np.float64)

    return predict, dict(steps=steps, trial_exposures=exposures)
