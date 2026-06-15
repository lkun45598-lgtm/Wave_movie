#!/usr/bin/env python3
"""Validate Bohai XYZ sparse-mask 2x baseline configs and optional model dry-runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml


CONFIG_DIR = Path("Ocean-Agent-SDK_core/configs/bohai_xyz_2x/baselines_xyz_sparsemask2x")
TRAINING_DIR = Path("Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked")

EXPECTED = {
    "dataset_root": "/data/Bohai_Sea/process_data_sparsemask_2x",
    "sample_factor": 1,
    "shape": [200, 150],
    "temporal_window": 5,
    "hr_dyn_vars": ["Vx", "Vy", "Vz"],
    "lr_dyn_vars": [
        "Vx_sparse",
        "Vx_interp",
        "Vy_sparse",
        "Vy_interp",
        "Vz_sparse",
        "Vz_interp",
        "mask_observed",
    ],
    "in_channels": 35,
    "out_channels": 3,
    "sparse_known_value_channels": [14, 16, 18],
    "sparse_known_mask_channel": 20,
    "loss_mask_mode": "active_missing",
    "loss_mask_observed_channel": 20,
}


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def assert_equal(errors: list[str], path: Path, key: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        errors.append(f"{path.name}: {key} expected {expected!r}, got {actual!r}")


def validate_config(path: Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    errors: list[str] = []
    data = cfg.get("data", {})
    model = cfg.get("model", {})
    opt = cfg.get("optimize", {})
    log = cfg.get("log", {})

    assert_equal(errors, path, "data.dataset_root", data.get("dataset_root"), EXPECTED["dataset_root"])
    assert_equal(errors, path, "data.sample_factor", data.get("sample_factor"), EXPECTED["sample_factor"])
    assert_equal(errors, path, "data.shape", data.get("shape"), EXPECTED["shape"])
    assert_equal(errors, path, "data.temporal_window", data.get("temporal_window"), EXPECTED["temporal_window"])
    assert_equal(errors, path, "data.hr_dyn_vars", data.get("hr_dyn_vars"), EXPECTED["hr_dyn_vars"])
    assert_equal(errors, path, "data.lr_dyn_vars", data.get("lr_dyn_vars"), EXPECTED["lr_dyn_vars"])
    assert_equal(errors, path, "model.in_channels", model.get("in_channels"), EXPECTED["in_channels"])
    assert_equal(errors, path, "model.out_channels", model.get("out_channels"), EXPECTED["out_channels"])
    assert_equal(
        errors,
        path,
        "model.sparse_known_value_channels",
        model.get("sparse_known_value_channels"),
        EXPECTED["sparse_known_value_channels"],
    )
    assert_equal(
        errors,
        path,
        "model.sparse_known_mask_channel",
        model.get("sparse_known_mask_channel"),
        EXPECTED["sparse_known_mask_channel"],
    )
    assert_equal(errors, path, "optimize.loss_mask_mode", opt.get("loss_mask_mode"), EXPECTED["loss_mask_mode"])
    assert_equal(
        errors,
        path,
        "optimize.loss_mask_observed_channel",
        opt.get("loss_mask_observed_channel"),
        EXPECTED["loss_mask_observed_channel"],
    )
    if not str(log.get("log_dir", "")).startswith(
        "/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/"
    ):
        errors.append(f"{path.name}: log.log_dir is not in the isolated baseline output root")

    return {
        "path": str(path),
        "model": model.get("name"),
        "status": "ok" if not errors else "failed",
        "errors": errors,
        "config": cfg,
    }


def dry_run_config(path: Path, cfg: dict[str, Any], device: str = "cpu") -> dict[str, Any]:
    import torch

    sys.path.insert(0, str(TRAINING_DIR.resolve()))
    from models import _model_dict

    model_name = cfg["model"]["name"]
    if model_name == "Galerkin_Transformer" and device == "cpu":
        return {
            "path": str(path),
            "model": model_name,
            "status": "skipped",
            "reason": "Galerkin positional embedding defaults to CUDA in this codebase; run --device cuda on a GPU node.",
        }
    model = _model_dict[model_name](cfg["model"]).to(device)
    model.eval()
    x = torch.randn(2, 64, 64, EXPECTED["in_channels"], device=device)
    with torch.no_grad():
        y = model(x)
    expected_shape = (2, 64, 64, EXPECTED["out_channels"])
    ok = tuple(y.shape) == expected_shape
    return {
        "path": str(path),
        "model": model_name,
        "status": "ok" if ok else "failed",
        "output_shape": list(y.shape),
        "expected_shape": list(expected_shape),
        "num_params": sum(p.numel() for p in model.parameters()),
        "error": "" if ok else "unexpected output shape",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model names/slugs to check, e.g. UNet2d fno2d_modes24.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(args.config_dir.glob("*.yaml"))
    if args.models:
        wanted = {item.lower() for item in args.models}
        paths = [
            path for path in paths
            if any(token in path.stem.lower() for token in wanted)
        ]

    validation = [validate_config(path) for path in paths]
    dry_runs = []
    if args.dry_run:
        for item in validation:
            if item["status"] != "ok":
                continue
            try:
                dry_runs.append(dry_run_config(Path(item["path"]), item["config"], args.device))
            except Exception as exc:  # noqa: BLE001 - report all dry-run failures.
                dry_runs.append(
                    {
                        "path": item["path"],
                        "model": item["model"],
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    output = {
        "config_dir": str(args.config_dir),
        "validated": [
            {key: value for key, value in item.items() if key != "config"}
            for item in validation
        ],
        "dry_runs": dry_runs,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))

    failed = [item for item in validation if item["status"] != "ok"]
    failed.extend(item for item in dry_runs if item["status"] not in {"ok", "skipped"})
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
