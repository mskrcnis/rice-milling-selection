"""Explicit future reproduction: fit one source/method/seed and evaluate four targets.

This command was not executed while preparing the evidence package.
"""
import argparse
import json
from pathlib import Path

from registry import JOINT, METHODS, PROGRAMS, SEEDS


def fit_joint(rows, method, seed, config):
    import numpy as np
    import torch
    from src.data import FeatureTransform
    from src.joint import episode_loss, make_joint
    from src.trial_batches import canonical_frame, groups_from, pack, seed_everything

    seed_everything(seed)
    rows = canonical_frame(rows)
    transform = FeatureTransform().fit(rows)
    model = make_joint(method, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0003)
    groups = groups_from(rows, transform.transform(rows))
    rng = np.random.default_rng(seed)
    steps, exposures = 0, 0
    while steps < 138:
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 32):
            chosen = [groups[i] for i in order[start:start + 32]]
            model.train()
            x, mask, h, y = pack(chosen, "cpu")
            optimizer.zero_grad(set_to_none=True)
            loss, _ = episode_loss(model, x, mask, h, y, draws=16)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            steps += 1
            exposures += len(chosen)
            if steps == 138:
                break

    @torch.inference_mode()
    def predict(frame):
        # Keep output in the caller's row order; row ordering inside each trial is canonical.
        canonical = canonical_frame(frame)
        batches = groups_from(canonical, transform.transform(canonical), labels=False)
        result = np.empty(len(canonical), dtype=float)
        model.eval()
        for start in range(0, len(batches), 32):
            chosen = batches[start:start + 32]
            x, mask, _, _ = pack(chosen, "cpu")
            values = (100 * torch.sigmoid(model(x, mask).mean)).numpy()
            for i, group in enumerate(chosen):
                result[group["indices"]] = values[i, :len(group["indices"])]
        lookup = dict(zip(canonical.row_id, result))
        return np.array([lookup[key] for key in frame.row_id])

    return predict, dict(updates=steps, trial_exposures=exposures,
                         alpha=0. if method == "Uncentered" else float(torch.sigmoid(model.gate_b).detach()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--source", choices=PROGRAMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory; existing results are never overwritten")
    import numpy as np
    from threadpoolctl import threadpool_limits
    from src.data import FEATURES, macro_mae, read_data
    from src.trial_batches import seed_everything
    training, targets = read_data(args.data)
    rows = training[args.source]
    config = json.loads((Path(__file__).resolve().parent / "configuration.json").read_text())["joint"]
    seed_everything(args.seed)
    with threadpool_limits(limits=1):
        if args.method in JOINT:
            predict, metadata = fit_joint(rows, args.method, args.seed, config)
        else:
            from src.benchmarks import fit_benchmark
            predict, metadata = fit_benchmark(args.method, rows, args.seed)
        args.output.mkdir(parents=True)
        scores = []
        for target in PROGRAMS:
            if target == args.source:
                continue
            frame = targets[target]
            assert set(frame.row_id).isdisjoint(rows.row_id) and set(frame.trial_id).isdisjoint(rows.trial_id)
            predictions = predict(frame if args.method in JOINT else frame[FEATURES].to_numpy())
            np.savez_compressed(args.output / f"{target}.npz", row_id=frame.row_id.to_numpy(dtype=str), prediction=predictions)
            scores.append(dict(source=args.source, target=target, model=args.method,
                               seed=None if args.method == "Mean" else args.seed, mae_pp=macro_mae(frame, predictions)))
        (args.output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
        serializable = {key: value.tolist() if hasattr(value, "tolist") else value for key, value in metadata.items()}
        (args.output / "fit.json").write_text(json.dumps(serializable, indent=2) + "\n")


if __name__ == "__main__":
    main()
