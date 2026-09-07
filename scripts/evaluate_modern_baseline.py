#!/usr/bin/env python3
"""Evaluate one newly trained modern baseline on the full WDM test set.

The script intentionally evaluates only one model per process so HAT and DRCT
can run concurrently on separate GPUs without racing on a shared JSON file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
os.chdir(PROJECT_ROOT)

import numpy as np  # noqa: E402
from scripts import evaluate_all_baselines as E  # noqa: E402


RUNS = {
    "HAT": PROJECT_ROOT / "outputs/baselines/hat_20260904_162325",
    "DRCT": PROJECT_ROOT / "outputs/baselines/drct_20260904_162325",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(RUNS), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results/metrics/wdm_paper/all_baselines_modern_20260905",
    )
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    threshold = PROJECT_ROOT / "results/metrics/wdm_paper/threshold_stats.npy"
    E._load_thresholds(threshold.resolve())
    run_dir = RUNS[args.model].resolve()
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "best_model.pth"
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing config/checkpoint in {run_dir}")

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[eval] {args.model} <- {run_dir}", flush=True)
    result, acc = E.evaluate_model(args.model, run_dir, 0)
    np.savez_compressed(
        args.output_dir / f"per_sample_{args.model}.npz",
        **{
            f"{E.CHANNEL_NAMES[channel]}_{key}": np.asarray(acc[channel][key])
            for channel in range(3)
            for key in E.KEYS
        },
    )
    (args.output_dir / f"{args.model}_results.json").write_text(
        json.dumps({"models": {args.model: result}, "errors": {}}, indent=2),
        encoding="utf-8",
    )
    metrics = result["avg"]
    print(
        f"{args.model}: samples={result['samples']} "
        f"RMSE={metrics['rmse']:.6e} PSNR={metrics['psnr']:.4f} "
        f"SSIM={metrics['ssim']:.6f} CSI={metrics['csi']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
