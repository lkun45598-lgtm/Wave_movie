#!/usr/bin/env python3
"""Evaluate a trained NZ FNO2d run in decoded physical space."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


CHANNEL_NAMES = ("Vx", "Vy", "Vz")
TRAINING_DIR = Path(__file__).resolve().parents[1] / (
    "Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
)


def _correlation(pred, target):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    if pred.std() < 1e-12 or target.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(pred, target)[0, 1])


def sample_metrics(pred, target):
    """Return PSNR, correlation, RMSE, and std ratio for each channel."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f"Expected matching [H, W, C] arrays, got {pred.shape} and {target.shape}"
        )

    metrics = []
    for channel in range(target.shape[-1]):
        pred_channel = pred[..., channel]
        target_channel = target[..., channel]
        mse = float(np.mean((pred_channel - target_channel) ** 2))
        rmse = float(np.sqrt(mse))
        data_range = float(target_channel.max() - target_channel.min())
        psnr = (
            float("inf")
            if mse == 0.0
            else float(20.0 * np.log10(data_range / rmse))
            if data_range > 0.0
            else 0.0
        )
        target_std = float(target_channel.std())
        std_ratio = (
            float(pred_channel.std() / target_std) if target_std >= 1e-12 else 0.0
        )
        metrics.append(
            {
                "psnr": psnr,
                "corr": _correlation(pred_channel, target_channel),
                "rmse": rmse,
                "std_ratio": std_ratio,
            }
        )
    return metrics


def summarize_metrics(records, channel_names):
    """Average per-sample metric records by channel and across channels."""
    if not records:
        raise ValueError("At least one metric record is required")
    if any(len(record) != len(channel_names) for record in records):
        raise ValueError("Every record must match channel_names")

    metric_names = ("psnr", "corr", "rmse", "std_ratio")
    summary = {}
    for channel_index, channel_name in enumerate(channel_names):
        summary[channel_name] = {
            metric: float(
                np.mean([record[channel_index][metric] for record in records])
            )
            for metric in metric_names
        }
    summary["all_channels"] = {
        metric: float(np.mean([summary[name][metric] for name in channel_names]))
        for metric in metric_names
    }
    return summary


def _build_trainer(run_dir):
    sys.path.insert(0, str(TRAINING_DIR))
    from trainers import _trainer_dict
    from utils.helper import load_config, set_seed

    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "best_model.pth"
    for path in (config_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    args = load_config({"config": str(config_path)})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = str(run_dir)
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = str(run_dir)

    set_seed(args["train"].get("seed", 42))
    trainer = _trainer_dict[args["model"]["name"]](args)
    trainer.load_model(str(checkpoint_path))
    trainer.model.eval()
    return trainer


def _decode_sample(trainer, sample_index):
    import torch

    dataset = trainer.test_loader.dataset
    sample = dataset[sample_index]
    x, y = sample[:2]
    x = x.unsqueeze(0).to(trainer.device)
    y = y.unsqueeze(0).to(trainer.device)

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=trainer.use_amp):
        pred = trainer.inference(x, y, output_shape=y.shape)

    norm_hr = (
        trainer.normalizer.get("hr")
        if isinstance(trainer.normalizer, dict)
        else trainer.normalizer
    )
    if norm_hr is not None:
        pred = norm_hr.decode(pred)
        y = norm_hr.decode(y)
    return (
        pred.squeeze(0).detach().cpu().float().numpy(),
        y.squeeze(0).detach().cpu().float().numpy(),
    )


def evaluate_run(run_dir, num_samples):
    import torch
    from tqdm import tqdm

    trainer = _build_trainer(run_dir)
    dataset = trainer.test_loader.dataset
    sample_count = min(int(num_samples), len(dataset))
    indices = np.linspace(0, len(dataset) - 1, sample_count).astype(int)
    indices = sorted(set(indices.tolist()))

    records = []
    filenames = []
    for index in tqdm(indices, desc="FNO2d physical evaluation"):
        pred, target = _decode_sample(trainer, index)
        records.append(sample_metrics(pred, target))
        filenames.append(str(dataset.filenames[index]))

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(run_dir / "best_model.pth"),
        "n_samples": len(indices),
        "channel_names": list(CHANNEL_NAMES),
        "sample_indices": indices,
        "sample_filenames": filenames,
        "metrics": summarize_metrics(records, CHANNEL_NAMES),
    }
    del trainer
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Timestamped FNO output directory")
    parser.add_argument("--num-samples", type=int, default=500)
    args = parser.parse_args()

    run_dir = Path(args.run).resolve()
    summary = evaluate_run(run_dir, args.num_samples)
    output_path = run_dir / "physical_metrics.json"
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
