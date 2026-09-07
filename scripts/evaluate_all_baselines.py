#!/usr/bin/env python3
"""Evaluate all trained learning baselines on the common physical-space test set.

The script uses the same metric definitions and normalization protocol as
``evaluate_wdm_paper_metrics.py`` while pointing at the current 400-epoch runs.
It writes a separate result file so previously published baseline numbers remain
available for provenance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[0]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics" / "wdm_paper"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
os.chdir(PROJECT_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from scripts import evaluate_wdm_paper_metrics as W  # noqa: E402


DEFAULT_MODEL_RUNS = {
    "FNO": Path("outputs/legacy_baselines/fno"),
    "UNet2d": Path("outputs/legacy_baselines/unet"),
    "EDM": Path("outputs/legacy_baselines/edm"),
    "EDSR": Path("outputs/baselines/edsr"),
    "MWCNN": Path("outputs/baselines/mwcnn"),
    "SwinIR": Path("outputs/baselines/swinir"),
    "HAT": Path("outputs/baselines/hat"),
    "DRCT": Path("outputs/baselines/drct"),
}

KEYS = ["mae", "mse", "rmse", "psnr", "ssim", "csi", "himse", "q0", "q1", "q2", "spec"]
CHANNEL_NAMES = ["Vx", "Vy", "Vz"]


def _accumulator():
    return {channel: {key: [] for key in KEYS} for channel in range(3)}


def _update(acc, sr, hr):
    for channel in range(3):
        prediction = sr[:, :, channel]
        target = hr[:, :, channel]
        acc[channel]["mae"].append(W.M.mae(prediction, target))
        acc[channel]["mse"].append(W.M.mse(prediction, target))
        acc[channel]["rmse"].append(W.M.rmse(prediction, target))
        acc[channel]["psnr"].append(W.M.psnr(prediction, target, W.DATA_MAX))
        acc[channel]["ssim"].append(W.M.ssim(prediction, target, K=7, data_range=W.DATA_MAX))
        acc[channel]["csi"].append(W.M.csi_mean(prediction, target, W.CSI_TAUS))
        acc[channel]["himse"].append(W.M.himse(prediction, target, W.HIMSE_TAU))
        acc[channel]["spec"].append(W.M.spectral_error(prediction, target))
        for index, quantile in enumerate(W.QUANTILES):
            acc[channel][f"q{index}"].append(
                abs(
                    np.percentile(np.abs(prediction), quantile)
                    - np.percentile(np.abs(target), quantile)
                )
            )


def _summarize(acc):
    average = {
        key: float(np.mean([np.mean(acc[channel][key]) for channel in range(3)]))
        for key in KEYS
    }
    per_channel = {
        CHANNEL_NAMES[channel]: {
            key: float(np.mean(acc[channel][key])) for key in KEYS
        }
        for channel in range(3)
    }
    return {"avg": average, "per_channel": per_channel}


def evaluate_model(name, run_dir, limit=0):
    trainer = W.build(run_dir)
    acc = _accumulator()
    count = 0
    try:
        for sr, hr in tqdm(W.iter_pairs(trainer, "full"), desc=name):
            _update(acc, sr, hr)
            count += 1
            if limit and count >= limit:
                break
    finally:
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = _summarize(acc)
    result["samples"] = count
    result["run"] = str(run_dir)
    return result, acc


def _load_thresholds(path):
    stats = np.load(path, allow_pickle=True).item()
    required = {"gmax", "P90", "P95", "P99"}
    missing = sorted(required.difference(stats))
    if missing:
        raise ValueError(f"threshold stats missing keys: {missing}")
    W.DATA_MAX = float(stats["gmax"])
    W.CSI_TAUS = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    W.HIMSE_TAU = float(stats["P99"])


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="test samples (0 = all)")
    parser.add_argument("--models", nargs="*", choices=sorted(DEFAULT_MODEL_RUNS), default=None)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--threshold-stats", type=Path, default=RESULTS_DIR / "threshold_stats.npy"
    )
    return parser


def main(argv=None):
    cli = build_parser().parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cli.gpu))
    _load_thresholds(cli.threshold_stats.resolve())

    selected = cli.models or list(DEFAULT_MODEL_RUNS)
    output_dir = cli.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "all_baselines_results.json"
    results = {}
    errors = {}

    for name in selected:
        run_dir = (PROJECT_ROOT / DEFAULT_MODEL_RUNS[name]).resolve()
        config_path = run_dir / "config.yaml"
        checkpoint_path = run_dir / "best_model.pth"
        if not config_path.is_file() or not checkpoint_path.is_file():
            errors[name] = f"missing config/checkpoint in {run_dir}"
            print(f"[skip] {name}: {errors[name]}", flush=True)
            continue
        print(f"\n[eval] {name} <- {run_dir}", flush=True)
        try:
            result, acc = evaluate_model(name, run_dir, cli.limit)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            print(f"[error] {name}: {errors[name]}", flush=True)
            continue
        results[name] = result
        np.savez_compressed(
            output_dir / f"per_sample_{name}.npz",
            **{
                f"{CHANNEL_NAMES[channel]}_{key}": np.asarray(acc[channel][key])
                for channel in range(3)
                for key in KEYS
            },
        )
        output_path.write_text(
            json.dumps({"models": results, "errors": errors}, indent=2),
            encoding="utf-8",
        )
        metrics = result["avg"]
        print(
            f"  samples={result['samples']} PSNR={metrics['psnr']:.3f} "
            f"SSIM={metrics['ssim']:.4f} RMSE={metrics['rmse']:.3e} "
            f"SpecErr={metrics['spec']:.4f}",
            flush=True,
        )

    output_path.write_text(
        json.dumps({"models": results, "errors": errors}, indent=2), encoding="utf-8"
    )
    print("\n" + "=" * 104)
    print("All learning baselines - physical-space test metrics")
    print("=" * 104)
    print(f"{'model':<10}{'N':>8}{'MAE':>12}{'RMSE':>12}{'PSNR':>10}{'SSIM':>10}{'CSI':>10}{'SpecErr':>12}")
    print("-" * 104)
    for name, result in results.items():
        m = result["avg"]
        print(
            f"{name:<10}{result['samples']:>8d}{m['mae']:>12.6f}{m['rmse']:>12.6f}"
            f"{m['psnr']:>10.3f}{m['ssim']:>10.4f}{m['csi']:>10.4f}{m['spec']:>12.4f}"
        )
    if errors:
        print(f"\nErrors: {json.dumps(errors, ensure_ascii=False)}")
    print(f"\nsaved: {output_path}")


if __name__ == "__main__":
    main()
