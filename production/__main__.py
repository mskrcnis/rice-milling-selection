"""Use ``python -m production --help``; fitting is never the default action."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .io import preflight, require, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline, explicit future preparation/fitting; no default fit.")
    sub = p.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight", help="Hash files and read package metadata; no learner imports")
    pre.add_argument("--raw-dir", type=Path)
    pre.add_argument("--prepared-dir", type=Path)
    pre.add_argument("--environment", choices=["core", "missing"], default="core")
    pre.add_argument("--report", type=Path)
    prepare = sub.add_parser("prepare", help="Construct inputs only; no PCA, fitting or prediction")
    prepare.add_argument("--raw-dir", required=True, type=Path)
    prepare.add_argument("--output-dir", required=True, type=Path)
    prepare.add_argument("--allow-preparation", action="store_true")
    prepare.add_argument("--verified-cache-dir", type=Path,
                         help="Optional, hash-checked article intermediates; not supplied with repository")
    fit = sub.add_parser("fit", help="Opt-in fitting of the archived recipes (not run in repository preparation)")
    fit.add_argument("--prepared-dir", required=True, type=Path)
    fit.add_argument("--output-dir", required=True, type=Path)
    fit.add_argument("--allow-training", action="store_true")
    fit.add_argument("--suite", choices=["main", "missing", "g7", "g5"], default="main")
    fit.add_argument("--design-dir", type=Path, help="Core fitting output, required for separate missing suite")
    fit.add_argument("--splits", nargs="+", help="Default: all six main splits; named subset for an explicit partial run")
    return p


def local_runtime(output: Path) -> None:
    """Set offline CPU settings before importing numerical libraries."""
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = "8"
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(cache),
                      XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"),
                      TORCH_HOME=str(cache / "torch"), HF_HOME=str(cache / "huggingface"), HF_HUB_OFFLINE="1")
    sys.dont_write_bytecode = True
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])

    def offline(event, _args):
        if event.startswith("socket."):
            raise RuntimeError("Production fitting is offline; acquire verified inputs separately")

    sys.addaudithook(offline)


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == "preflight":
        result = preflight(args.raw_dir, args.prepared_dir, args.environment)
        if args.report:
            write_json(args.report, result)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 2
    if args.command == "prepare":
        require(args.allow_preparation, "Preparation requires --allow-preparation; nothing has been read or fitted")
        require(args.output_dir.resolve() != args.raw_dir.resolve(), "Output directory must differ from raw inputs")
        if args.verified_cache_dir is not None:
            require(args.output_dir.resolve() != args.verified_cache_dir.resolve(), "Output directory must differ from verified inputs")
        local_runtime(args.output_dir.resolve())
        from .prepare import prepare

        prepare(args.raw_dir, args.output_dir, args.verified_cache_dir)
    else:
        require(args.allow_training, "Fitting requires --allow-training; no numerical library or model was loaded")
        require(args.output_dir.resolve() != args.prepared_dir.resolve(), "Fit outputs must differ from prepared inputs")
        local_runtime(args.output_dir.resolve())
        from .fit import run

        run(args.prepared_dir, args.output_dir, args.suite, args.splits, args.design_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        raise SystemExit(2)
