#!/usr/bin/env python3
"""Merge one-seed repeated-sampling workers and evaluate the full ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wavelet_resshift.evaluation import wdm_metrics as W


CHANNELS = ("Vx", "Vy", "Vz")
KEYS = ("mae", "mse", "rmse", "psnr", "ssim", "csi", "himse", "spec")


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _metric(sr, hr, data_max, taus, himse_tau):
    return {
        "mae": W.mae(sr, hr),
        "mse": W.mse(sr, hr),
        "rmse": W.rmse(sr, hr),
        "psnr": W.psnr(sr, hr, data_max),
        "ssim": W.ssim(sr, hr, K=7, data_range=data_max),
        "csi": W.csi_mean(sr, hr, taus),
        "himse": W.himse(sr, hr, himse_tau),
        "spec": W.spectral_error(sr, hr),
    }


def _summary(acc):
    return {
        "avg": {k: float(np.mean([acc[c][k] for c in CHANNELS])) for k in KEYS},
        "per_channel": {
            c: {k: float(np.mean(acc[c][k])) for k in KEYS} for c in CHANNELS
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--members-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path(
            "data/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42/"
            "test/hr"
        ),
    )
    parser.add_argument(
        "--legacy-per-sample",
        type=Path,
        default=Path("results/metrics/wdm_paper/per_sample_V5_ours.npz"),
    )
    parser.add_argument(
        "--threshold-stats",
        type=Path,
        default=Path("results/metrics/wdm_paper/threshold_stats.npy"),
    )
    args = parser.parse_args()
    if len(args.seeds) < 2:
        raise ValueError("at least two member seeds are required")

    member_paths = []
    for seed in args.seeds:
        path = args.members_root / f"member_{seed}" / "predictions_float32.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 5 or arr.shape[0] != 1:
            raise ValueError(f"expected one-member array at {path}, got {arr.shape}")
        if not np.isfinite(arr).all() or not np.count_nonzero(arr):
            raise ValueError(f"member is empty or non-finite: {path}")
        member_paths.append(path)

    first = np.load(member_paths[0], mmap_mode="r")
    shape = (len(member_paths),) + tuple(first.shape[1:])
    if shape[1:] != (1265, 200, 148, 3):
        raise ValueError(f"unexpected prediction shape: {shape}")
    members = [np.load(path, mmap_mode="r")[0] for path in member_paths]

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    final_pred_path = out_dir / "predictions_float32.npy"
    final_pred = np.lib.format.open_memmap(
        final_pred_path, mode="w+", dtype="float32", shape=shape
    )
    for member_index, member in enumerate(members):
        final_pred[member_index] = member
    final_pred.flush()

    stats = np.load(args.threshold_stats, allow_pickle=True).item()
    data_max = float(stats["gmax"])
    taus = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    himse_tau = float(stats["P99"])
    target_files = {
        c: sorted((args.target_root / c).glob("*.npy")) for c in CHANNELS
    }
    if any(len(target_files[c]) != shape[1] for c in CHANNELS):
        raise ValueError("target file count does not match prediction count")

    ensemble_acc = {c: {k: [] for k in KEYS} for c in CHANNELS}
    member_acc = [
        {c: {k: [] for k in KEYS} for c in CHANNELS} for _ in members
    ]
    spread_values = []
    error_values = []
    overlaps = []
    interval_hits = 0
    interval_total = 0
    mean_arr = np.empty(shape[1:], dtype=np.float32)
    std_arr = np.empty(shape[1:], dtype=np.float32)
    lower_arr = np.empty(shape[1:], dtype=np.float32)
    upper_arr = np.empty(shape[1:], dtype=np.float32)

    for index in range(shape[1]):
        target = np.stack(
            [np.load(target_files[c][index]) for c in CHANNELS], axis=-1
        ).astype(np.float32, copy=False)
        sample_members = np.stack([member[index] for member in members], axis=0)
        mean = sample_members.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = sample_members.std(axis=0, dtype=np.float64).astype(np.float32)
        lower = np.percentile(sample_members, 5.0, axis=0).astype(np.float32)
        upper = np.percentile(sample_members, 95.0, axis=0).astype(np.float32)
        mean_arr[index], std_arr[index] = mean, std
        lower_arr[index], upper_arr[index] = lower, upper

        abs_error = np.abs(mean - target).mean(axis=-1)
        spread = std.mean(axis=-1)
        spread_values.append(spread.reshape(-1))
        error_values.append(abs_error.reshape(-1))
        interval_hits += int(((target >= lower) & (target <= upper)).sum())
        interval_total += target.size
        high_unc = spread >= np.percentile(spread, 90.0)
        high_err = abs_error >= np.percentile(abs_error, 90.0)
        overlaps.append(float((high_unc & high_err).sum() / max(int(high_err.sum()), 1)))

        for channel_index, channel in enumerate(CHANNELS):
            hr = target[..., channel_index]
            ensemble_acc[channel]["mae"].append(W.mae(mean[..., channel_index], hr))
            ensemble_acc[channel]["mse"].append(W.mse(mean[..., channel_index], hr))
            ensemble_acc[channel]["rmse"].append(W.rmse(mean[..., channel_index], hr))
            ensemble_acc[channel]["psnr"].append(W.psnr(mean[..., channel_index], hr, data_max))
            ensemble_acc[channel]["ssim"].append(W.ssim(mean[..., channel_index], hr, K=7, data_range=data_max))
            ensemble_acc[channel]["csi"].append(W.csi_mean(mean[..., channel_index], hr, taus))
            ensemble_acc[channel]["himse"].append(W.himse(mean[..., channel_index], hr, himse_tau))
            ensemble_acc[channel]["spec"].append(W.spectral_error(mean[..., channel_index], hr))
            for member_index, member in enumerate(members):
                values = _metric(member[index, ..., channel_index], hr, data_max, taus, himse_tau)
                for key in KEYS:
                    member_acc[member_index][channel][key].append(values[key])

        if (index + 1) % 100 == 0:
            print(f"evaluated {index + 1}/{shape[1]}", flush=True)

    np.savez_compressed(
        out_dir / "ensemble_statistics.npz",
        mean=mean_arr,
        std=std_arr,
        lower=lower_arr,
        upper=upper_arr,
    )
    spread = np.concatenate(spread_values)
    error = np.concatenate(error_values)
    legacy = np.load(args.legacy_per_sample)
    legacy_avg = {
        k: float(np.mean([legacy[f"{c}_{k}"] for c in CHANNELS])) for k in KEYS
    }
    ensemble_summary = _summary(ensemble_acc)
    member_summaries = {
        str(seed): _summary(member_acc[i]) for i, seed in enumerate(args.seeds)
    }
    payload = {
        "protocol": {
            "samples": shape[1],
            "seeds": [int(seed) for seed in args.seeds],
            "prediction_shape": list(shape),
            "interval": "empirical 5th-95th percentile across members",
            "target_root": str(args.target_root.resolve()),
            "metric_thresholds": {
                "data_max": data_max,
                "CSI": taus,
                "HIMSE": himse_tau,
            },
        },
        "metrics_ensemble_mean": ensemble_summary,
        "metrics_members": member_summaries,
        "comparison_to_legacy_single": {
            "legacy_single_avg": legacy_avg,
            "ensemble_mean_minus_legacy": {
                k: ensemble_summary["avg"][k] - legacy_avg[k] for k in KEYS
            },
        },
        "uncertainty": {
            "mean_pixel_std": float(std_arr.mean()),
            "p95_pixel_std": float(np.percentile(std_arr, 95.0)),
            "mean_interval_width": float((upper_arr - lower_arr).mean()),
            "interval_coverage": float(interval_hits / max(interval_total, 1)),
            "spread_abs_error_pearson": _pearson(spread, error),
            "spread_abs_error_spearman": _pearson(_rankdata(spread), _rankdata(error)),
            "high_uncertainty_high_error_overlap_at_90pct": float(np.mean(overlaps)),
        },
        "artifacts": {
            "predictions": str(final_pred_path),
            "statistics_npz": str(out_dir / "ensemble_statistics.npz"),
            "member_prediction_files": [str(path) for path in member_paths],
        },
    }
    output_json = out_dir / "repeated_sampling_metrics.json"
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metrics_ensemble_mean"], indent=2), flush=True)
    print(json.dumps(payload["uncertainty"], indent=2), flush=True)
    print(f"saved: {output_json}", flush=True)


if __name__ == "__main__":
    main()
