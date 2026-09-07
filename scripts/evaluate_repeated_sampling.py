#!/usr/bin/env python3
"""Repeated stochastic sampling and uncertainty evaluation for Wavelet-ResShift."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
DEFAULT_RUN = Path("outputs/wavelet_resshift")
FRAME_RE = re.compile(r"_(\d+)(?:\.npy)?$")


def _frame_name(name):
    match = FRAME_RE.search(Path(str(name)).name)
    return int(match.group(1)) if match else None


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _spearman(x, y):
    return _pearson(_rankdata(np.asarray(x).reshape(-1)), _rankdata(np.asarray(y).reshape(-1)))


def _metric_summary(prediction, target, W, data_max, csi_taus, himse_tau):
    # Average the exact WDM-paper metrics over the three velocity components.
    metrics = {key: [] for key in ("mae", "mse", "rmse", "psnr", "ssim", "csi", "himse", "spec")}
    for channel in range(3):
        sr = prediction[..., channel]
        hr = target[..., channel]
        metrics["mae"].append(W.M.mae(sr, hr))
        metrics["mse"].append(W.M.mse(sr, hr))
        metrics["rmse"].append(W.M.rmse(sr, hr))
        metrics["psnr"].append(W.M.psnr(sr, hr, data_max))
        metrics["ssim"].append(W.M.ssim(sr, hr, K=7, data_range=data_max))
        metrics["csi"].append(W.M.csi_mean(sr, hr, csi_taus))
        metrics["himse"].append(W.M.himse(sr, hr, himse_tau))
        metrics["spec"].append(W.M.spectral_error(sr, hr))
    return {key: float(np.mean(value)) for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=0, help="frames (0=all 1265)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 50)))
    parser.add_argument("--output-dir", type=Path, default=Path("results/metrics/repeated_sampling"))
    parser.add_argument("--smoke", action="store_true", help="use 20 samples")
    parser.add_argument(
        "--single-member",
        action="store_true",
        help=(
            "allow one seed for distributed member generation; uncertainty "
            "statistics are finalized later by the merge step"
        ),
    )
    cli = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cli.gpu)
    import torch
    from utils.helper import set_seed
    from scripts import evaluate_wdm_paper_metrics as W
    from scripts.evaluate_nz_wavelet_resshift import build_trainer, reconstruct_sample

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run repeated sampling on a GPU node")
    run = cli.run if cli.run.is_absolute() else PROJECT_ROOT / cli.run
    run = run.resolve()
    checkpoint = run / "best_model.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    out_dir = cli.output_dir if cli.output_dir.is_absolute() else PROJECT_ROOT / cli.output_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer, _ = build_trainer(run, checkpoint)
    dataset = trainer.test_loader.dataset
    n_total = len(dataset.x)
    n_samples = min(20 if cli.smoke else n_total, cli.num_samples or n_total)
    indices = np.arange(n_samples, dtype=np.int64)
    filenames = [str(dataset.filenames[int(i)]) for i in indices]
    seeds = [int(seed) for seed in cli.seeds]
    n_members = len(seeds)
    if n_members < 2 and not cli.single_member:
        raise ValueError("at least two seeds are required for uncertainty intervals")

    # A memory-mapped tensor keeps the full ensemble on disk while allowing
    # post-processing without holding all members in RAM.
    shape = (n_members, n_samples, 200, 148, 3)
    pred_path = out_dir / "predictions_float32.npy"
    predictions = np.lib.format.open_memmap(pred_path, mode="w+", dtype="float32", shape=shape)
    timings = []
    with torch.no_grad():
        for member, seed in enumerate(seeds):
            set_seed(seed)
            start = time.perf_counter()
            for position, index in enumerate(indices):
                result = reconstruct_sample(trainer, dataset, int(index))
                predictions[member, position] = result["sr"]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            timings.append(elapsed)
            print(f"member {member + 1}/{n_members} seed={seed}: {elapsed:.2f}s", flush=True)
    predictions.flush()

    # Common fixed thresholds used by the WDM-paper evaluator.
    stats_path = PROJECT_ROOT / "results/metrics/wdm_paper/threshold_stats.npy"
    stats = np.load(stats_path, allow_pickle=True).item()
    data_max = float(stats["gmax"])
    csi_taus = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    himse_tau = float(stats["P99"])

    mean = np.asarray(predictions).mean(axis=0, dtype=np.float64).astype("float32")
    std = np.asarray(predictions).std(axis=0, dtype=np.float64).astype("float32")
    lower = np.percentile(np.asarray(predictions), 5.0, axis=0).astype("float32")
    upper = np.percentile(np.asarray(predictions), 95.0, axis=0).astype("float32")
    np.savez_compressed(out_dir / "ensemble_statistics.npz", mean=mean, std=std, lower=lower, upper=upper)

    metric_rows = []
    spread_values = []
    error_values = []
    interval_hits = 0
    interval_total = 0
    high_overlap = []
    event_rows = {}
    for position, index in enumerate(indices):
        target = trainer.normalizer["hr"].decode(dataset.y[int(index)].unsqueeze(0)).squeeze(0).cpu().numpy() \
            if isinstance(trainer.normalizer, dict) else dataset.y[int(index)].cpu().numpy()
        pred_mean = mean[position]
        pred_std = std[position]
        row = _metric_summary(pred_mean, target, W, data_max, csi_taus, himse_tau)
        row["index"] = int(index)
        row["filename"] = filenames[position]
        metric_rows.append(row)

        abs_error = np.abs(pred_mean - target).mean(axis=-1)
        spread = pred_std.mean(axis=-1)
        spread_values.append(spread.reshape(-1))
        error_values.append(abs_error.reshape(-1))
        hit = (target >= lower[position]) & (target <= upper[position])
        interval_hits += int(hit.sum())
        interval_total += int(hit.size)
        high_unc = spread >= np.percentile(spread, 90.0)
        high_err = abs_error >= np.percentile(abs_error, 90.0)
        high_overlap.append(float((high_unc & high_err).sum() / max(int(high_err.sum()), 1)))
        event = filenames[position].split("/")[-1].rsplit("_", 1)[0]
        event_rows.setdefault(event, []).append({"index": int(index), "mean_std": float(spread.mean()), "mean_abs_error": float(abs_error.mean())})

    spread_values = np.concatenate(spread_values)
    error_values = np.concatenate(error_values)
    per_sample_mean = {key: float(np.mean([row[key] for row in metric_rows])) for key in metric_rows[0] if key in {"mae", "mse", "rmse", "psnr", "ssim", "csi", "himse", "spec"}}
    event_summary = {
        event: {
            "frames": len(rows),
            "mean_std": float(np.mean([row["mean_std"] for row in rows])),
            "mean_abs_error": float(np.mean([row["mean_abs_error"] for row in rows])),
        }
        for event, rows in event_rows.items()
    }
    payload = {
        "protocol": {
            "run": str(run),
            "checkpoint": str(checkpoint),
            "samples": int(n_samples),
            "total_test_samples": int(n_total),
            "seeds": seeds,
            "interval": "empirical 5th-95th percentile across members",
            "prediction_shape": list(shape),
            "gpu_visible_index": int(cli.gpu),
            "gpu": torch.cuda.get_device_name(0),
        },
        "metrics_ensemble_mean": per_sample_mean,
        "uncertainty": {
            "mean_pixel_std": float(std.mean()),
            "p95_pixel_std": float(np.percentile(std, 95.0)),
            "mean_interval_width": float((upper - lower).mean()),
            "interval_coverage": float(interval_hits / max(interval_total, 1)),
            "spread_abs_error_pearson": _pearson(spread_values, error_values),
            "spread_abs_error_spearman": _spearman(spread_values, error_values),
            "high_uncertainty_high_error_overlap_at_90pct": float(np.mean(high_overlap)),
        },
        "timing": {"member_seconds": timings, "total_seconds": float(np.sum(timings))},
        "per_sample": metric_rows,
        "per_event": event_summary,
        "artifacts": {
            "predictions_memmap": str(pred_path),
            "statistics_npz": str(out_dir / "ensemble_statistics.npz"),
        },
    }
    (out_dir / "repeated_sampling_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"metrics_ensemble_mean": per_sample_mean, "uncertainty": payload["uncertainty"]}, indent=2), flush=True)
    print(f"saved: {out_dir / 'repeated_sampling_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
