#!/usr/bin/env python3
"""Resolve leakage-free V3/V4 configs for the NZ frames 5-59 experiment."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import yaml


FRAME_MAX_EXCLUSIVE = 60
EXPECTED_TEST_SAMPLES = 1265


def _clean_dataset_path(dataset_root: str | Path) -> str:
    resolved = Path(dataset_root).resolve()
    path_text = str(resolved)
    if "f5to79" in path_text or "f5to59" not in path_text:
        raise ValueError("dataset path must identify the clean f5to59 protocol")
    return path_text


def _set_run_paths(config: dict, run_dir: str | Path, saving_name: str) -> None:
    resolved = str(Path(run_dir).resolve())
    config.setdefault("log", {})["log_dir"] = resolved
    config.setdefault("train", {})["saving_path"] = resolved
    config["train"]["saving_name"] = saving_name


def _validate_wavelet_stats(stats: dict) -> None:
    mean = stats.get("mean")
    std = stats.get("std")
    if not isinstance(mean, list) or not isinstance(std, list):
        raise ValueError("wavelet statistics must contain mean and std lists")
    if len(mean) != 12 or len(std) != 12:
        raise ValueError("expected statistics for exactly 12 wavelet channels")
    values = [float(value) for value in mean + std]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("wavelet statistics must be finite")
    if any(float(value) <= 0.0 for value in std):
        raise ValueError("wavelet standard deviations must be positive")


def prepare_v3_config(base: dict, dataset_root: str | Path, run_dir: str | Path) -> dict:
    """Create a random-initialized V3 config with an exposure-matched budget."""
    config = copy.deepcopy(base)
    config.setdefault("data", {})["dataset_root"] = _clean_dataset_path(dataset_root)
    config["data"]["max_frame"] = FRAME_MAX_EXCLUSIVE
    config.setdefault("evaluation", {})["expected_test_samples"] = EXPECTED_TEST_SAMPLES
    config.setdefault("train", {}).update(
        {
            "epochs": 410,
            "load_ckpt": False,
            "ckpt_path": "",
        }
    )
    config.setdefault("schedule", {})["step_size"] = 205
    config.setdefault("wavelet", {}).update(
        {
            "stats_ready": False,
            "mean": [],
            "std": [],
        }
    )
    _set_run_paths(
        config,
        run_dir,
        "nz_wavefield_wavelet_resshift_xyz_4x_v3_f5to59_clean",
    )
    return config


def prepare_v4_config(
    base: dict,
    dataset_root: str | Path,
    clean_v3_checkpoint: str | Path,
    stats: dict,
    run_dir: str | Path,
) -> dict:
    """Create a provisional V4 config initialized only from the clean V3."""
    checkpoint = Path(clean_v3_checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"clean V3 checkpoint not found: {checkpoint}")
    if "f5to79" in str(checkpoint):
        raise ValueError("checkpoint trained on frames 60-79 is forbidden")
    _validate_wavelet_stats(stats)

    config = copy.deepcopy(base)
    config.setdefault("data", {})["dataset_root"] = _clean_dataset_path(dataset_root)
    config["data"]["max_frame"] = FRAME_MAX_EXCLUSIVE
    config.setdefault("evaluation", {})["expected_test_samples"] = EXPECTED_TEST_SAMPLES
    config.setdefault("train", {}).update(
        {
            "epochs": 220,
            "load_ckpt": False,
            "ckpt_path": "",
        }
    )
    config.setdefault("schedule", {})["step_size"] = 110
    config.setdefault("wavefront_v4", {}).update(
        {
            "pretrained_v3_path": str(checkpoint),
            "loss_delay_epochs": 7,
            "loss_warmup_epochs": 21,
        }
    )
    config.setdefault("wavelet", {}).update(
        {
            "stats_ready": True,
            "mean": [float(value) for value in stats["mean"]],
            "std": [float(value) for value in stats["std"]],
        }
    )
    _set_run_paths(
        config,
        run_dir,
        "nz_wavefield_pcwg_resshift_xyz_4x_v4_f5to59_clean",
    )
    return config


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_yaml(config: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    v3 = subparsers.add_parser("v3")
    v3.add_argument("--base", required=True)
    v3.add_argument("--dataset", required=True)
    v3.add_argument("--run-dir", required=True)
    v3.add_argument("--output", required=True)

    v4 = subparsers.add_parser("v4")
    v4.add_argument("--base", required=True)
    v4.add_argument("--dataset", required=True)
    v4.add_argument("--run-dir", required=True)
    v4.add_argument("--v3-checkpoint", required=True)
    v4.add_argument("--wavelet-stats", required=True)
    v4.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = _load_yaml(args.base)
    if args.command == "v3":
        config = prepare_v3_config(base, args.dataset, args.run_dir)
    else:
        config = prepare_v4_config(
            base,
            args.dataset,
            args.v3_checkpoint,
            _load_json(args.wavelet_stats),
            args.run_dir,
        )
    _write_yaml(config, args.output)
    print(Path(args.output).resolve())


if __name__ == "__main__":
    main()
