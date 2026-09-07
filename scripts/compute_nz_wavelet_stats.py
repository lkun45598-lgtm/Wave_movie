#!/usr/bin/env python3
"""Compute train-only Haar coefficient statistics and update a run config."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(TRAINING_DIR))

from datasets import _dataset_dict  # noqa: E402
from models.resshift.models.wavelet import haar_dwt2d  # noqa: E402
from utils.helper import load_config  # noqa: E402


def _sequence_target_from_y_seq(y_seq):
    """Flatten [b, T, H, W, C] supervision frames into frame-major [b, H, W, T*C].

    Mirrors BaseTrainer._temporal_sequence_target_from_y_seq so the coefficient
    channel order used for statistics matches the training target exactly.
    """
    batch, sequence_length, height, width, channels = y_seq.shape
    return (
        y_seq.permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(batch, height, width, sequence_length * channels)
    )


def coefficient_statistics(
    target_nhwc, batch_size=32, supervision_indices=None
):
    if target_nhwc.ndim != 4:
        raise ValueError(f"Expected NHWC targets, got {tuple(target_nhwc.shape)}")
    if supervision_indices is not None and supervision_indices.ndim != 2:
        raise ValueError(
            "supervision_indices must be [N, T], got "
            f"{tuple(supervision_indices.shape)}"
        )

    num_samples = (
        supervision_indices.shape[0]
        if supervision_indices is not None
        else target_nhwc.shape[0]
    )
    channel_sum = None
    channel_square_sum = None
    count = 0
    for start in range(0, num_samples, batch_size):
        if supervision_indices is not None:
            # Gather the T-frame supervision window per sample and stack the
            # frames along channels exactly as the trainer does at train time.
            idx = supervision_indices[start : start + batch_size]
            seq = target_nhwc[idx]  # [b, T, H, W, C]
            batch_nhwc = _sequence_target_from_y_seq(seq)
        else:
            batch_nhwc = target_nhwc[start : start + batch_size]
        batch = batch_nhwc.permute(0, 3, 1, 2)
        coeff = haar_dwt2d(batch).to(torch.float64)
        batch_sum = coeff.sum(dim=(0, 2, 3))
        batch_square_sum = coeff.square().sum(dim=(0, 2, 3))
        channel_sum = batch_sum if channel_sum is None else channel_sum + batch_sum
        channel_square_sum = (
            batch_square_sum
            if channel_square_sum is None
            else channel_square_sum + batch_square_sum
        )
        count += coeff.shape[0] * coeff.shape[2] * coeff.shape[3]

    mean = channel_sum / count
    variance = channel_square_sum / count - mean.square()
    std = variance.clamp_min(0.0).sqrt()
    return mean.to(torch.float32), std.to(torch.float32), count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Resolved run YAML to update")
    parser.add_argument("--output", required=True, help="Statistics JSON output")
    parser.add_argument("--batch-size", type=int, default=32)
    cli = parser.parse_args()

    config_path = Path(cli.config).resolve()
    output_path = Path(cli.output).resolve()
    args = load_config({"config": str(config_path)})
    dataset_name = args["data"]["name"]
    dataset = _dataset_dict[dataset_name](args["data"])
    target = dataset.train_dataset.y
    supervision_indices = getattr(
        dataset.train_dataset, "temporal_supervision_indices", None
    )
    mean, std, count = coefficient_statistics(
        target,
        batch_size=cli.batch_size,
        supervision_indices=supervision_indices,
    )

    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise RuntimeError("Non-finite wavelet statistics")
    if torch.any(std < 1e-6):
        bad = torch.nonzero(std < 1e-6).flatten().tolist()
        raise RuntimeError(f"Near-zero wavelet standard deviation in channels {bad}")

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config.setdefault("wavelet", {})["mean"] = mean.tolist()
    config["wavelet"]["std"] = std.tolist()
    config["wavelet"]["stats_ready"] = True
    with config_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)

    dyn_vars = list(args["data"].get("hr_dyn_vars") or ["Vx", "Vy", "Vz"])
    num_physical = mean.numel() // 4
    frames = num_physical // len(dyn_vars)
    bands = ["LL", "LH", "HL", "HH"]
    if frames <= 1:
        # Single-frame layout: <band>_<var>
        channel_order = [f"{band}_{var}" for band in bands for var in dyn_vars]
    else:
        # Sequence layout: <band>_f<frame>_<var>, frame-major within each band.
        channel_order = [
            f"{band}_f{frame}_{var}"
            for band in bands
            for frame in range(frames)
            for var in dyn_vars
        ]
    payload = {
        "config": str(config_path),
        "dataset": dataset_name,
        "train_samples": int(
            supervision_indices.shape[0]
            if supervision_indices is not None
            else target.shape[0]
        ),
        "coefficient_values_per_channel": int(count),
        "temporal_frames": int(frames),
        "channel_order": channel_order,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
