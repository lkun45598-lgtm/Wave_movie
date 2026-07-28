#!/usr/bin/env python3
"""Compute train-only Haar coefficient statistics and update a run config."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
sys.path.insert(0, str(TRAINING_DIR))

from datasets import _dataset_dict  # noqa: E402
from models.resshift.models.wavelet import haar_dwt2d  # noqa: E402
from utils.helper import load_config  # noqa: E402


def coefficient_statistics(target_nhwc, batch_size=32):
    if target_nhwc.ndim != 4:
        raise ValueError(f"Expected NHWC targets, got {tuple(target_nhwc.shape)}")

    channel_sum = None
    channel_square_sum = None
    count = 0
    for start in range(0, target_nhwc.shape[0], batch_size):
        batch = target_nhwc[start : start + batch_size].permute(0, 3, 1, 2)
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
    mean, std, count = coefficient_statistics(target, batch_size=cli.batch_size)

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

    payload = {
        "config": str(config_path),
        "dataset": dataset_name,
        "train_samples": int(target.shape[0]),
        "coefficient_values_per_channel": int(count),
        "channel_order": [
            "LL_Vx", "LL_Vy", "LL_Vz",
            "LH_Vx", "LH_Vy", "LH_Vz",
            "HL_Vx", "HL_Vy", "HL_Vz",
            "HH_Vx", "HH_Vy", "HH_Vz",
        ],
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
