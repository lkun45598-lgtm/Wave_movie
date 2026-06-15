#!/usr/bin/env python3
"""Generate isolated Bohai XYZ sparse-mask 2x baseline configs.

This suite targets same-grid sparse reconstruction, not geometric 2x/4x SR.
Inputs are five temporal frames of
Vx_sparse/Vx_interp/Vy_sparse/Vy_interp/Vz_sparse/Vz_interp/mask_observed.
The center frame is supervised against Vx/Vy/Vz.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import yaml


TASK_NAME = "bohai_xyz_sparsemask2x"
DATASET_ROOT = "/data/Bohai_Sea/process_data_sparsemask_2x"
OUTPUT_ROOT = "/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x"

HR_VARS = ["Vx", "Vy", "Vz"]
LR_VARS = [
    "Vx_sparse",
    "Vx_interp",
    "Vy_sparse",
    "Vy_interp",
    "Vz_sparse",
    "Vz_interp",
    "mask_observed",
]

TEMPORAL_WINDOW = 5
CHANNELS_PER_FRAME = len(LR_VARS)
IN_CHANNELS = TEMPORAL_WINDOW * CHANNELS_PER_FRAME
OUT_CHANNELS = len(HR_VARS)
CENTER_START = (TEMPORAL_WINDOW // 2) * CHANNELS_PER_FRAME
SPARSE_VALUE_CHANNELS = [CENTER_START + 0, CENTER_START + 2, CENTER_START + 4]
INTERP_VALUE_CHANNELS = [CENTER_START + 1, CENTER_START + 3, CENTER_START + 5]
MASK_CHANNEL = CENTER_START + 6


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "UNet2d": {
        "slug": "unet2d",
        "status": "ready",
        "batch_size": 64,
        "eval_batch_size": 64,
        "use_amp": True,
        "gradient_checkpointing": False,
        "model": {
            "init_features": 64,
            "scale_factor": 1,
            "model_divisor": 16,
        },
    },
    "Temporal3DUNet": {
        "slug": "temporal3dunet",
        "status": "ready",
        "batch_size": 48,
        "eval_batch_size": 48,
        "use_amp": True,
        "gradient_checkpointing": False,
        "model": {
            "init_features": 24,
            "temporal_window": TEMPORAL_WINDOW,
            "channels_per_frame": CHANNELS_PER_FRAME,
            "upscale_factor": 1,
            "model_divisor": 8,
        },
    },
    "EDSR": {
        "slug": "edsr_restoration",
        "status": "ready",
        "batch_size": 64,
        "eval_batch_size": 64,
        "use_amp": True,
        "gradient_checkpointing": False,
        "model": {
            "n_feats": 64,
            "n_res_blocks": 16,
            "upscale_factor": 1,
            "model_divisor": 1,
        },
        "note": "EDSR scale=1 is used as a residual CNN restoration baseline, not geometric SR.",
    },
    "SwinIR": {
        "slug": "swinir_restoration",
        "status": "ready",
        "batch_size": 24,
        "eval_batch_size": 24,
        "use_amp": True,
        "gradient_checkpointing": True,
        "model": {
            "img_size": 64,
            "patch_size": 1,
            "embed_dim": 96,
            "depths": [4, 4, 4, 4],
            "num_heads": [4, 4, 4, 4],
            "window_size": 8,
            "mlp_ratio": 2,
            "qkv_bias": True,
            "qk_scale": None,
            "drop_rate": 0.0,
            "attn_drop_rate": 0.0,
            "drop_path_rate": 0.1,
            "ape": False,
            "patch_norm": True,
            "use_checkpoint": True,
            "upscale_factor": 1,
            "img_range": 1.0,
            "upsampler": "pixelshuffle",
            "resi_connection": "1conv",
            "mean": 0,
            "std": 1,
            "model_divisor": 8,
        },
        "note": "SwinIR uses pixelshuffle with upscale=1; this keeps same-grid output while avoiding the 35-channel residual-add path.",
    },
    "FNO2d": {
        "slug": "fno2d_modes24",
        "status": "dry_run_required",
        "batch_size": 16,
        "eval_batch_size": 16,
        "use_amp": False,
        "gradient_checkpointing": False,
        "model": {
            "modes1": [24, 24, 24, 24],
            "modes2": [24, 24, 24, 24],
            "width": 64,
            "fc_dim": 128,
            "layers": [64, 64, 64, 64, 64],
            "act": "gelu",
            "pos_dim": 2,
            "in_dim": IN_CHANNELS,
            "out_dim": OUT_CHANNELS,
            "upsample_factor": [1, 1],
            "model_divisor": 1,
        },
        "note": "Same-grid FNO with higher modes; dry-run required because the original implementation was written for SR.",
    },
    "M2NO2d": {
        "slug": "m2no2d",
        "status": "dry_run_required",
        "batch_size": 16,
        "eval_batch_size": 16,
        "use_amp": False,
        "gradient_checkpointing": False,
        "model": {
            "num_layer": 5,
            "k": 8,
            "c": 2,
            "grid_levels": [1, 1, 2, 2, 2, 3],
            "padding_mode": "circular",
            "bias": True,
            "base": "legendre",
            "norm": True,
            "activation": "gelu",
            "resolutions": [64, 64],
            "model_divisor": 1,
        },
    },
    "Galerkin_Transformer": {
        "slug": "galerkin_transformer",
        "status": "dry_run_required",
        "batch_size": 8,
        "eval_batch_size": 8,
        "use_amp": True,
        "gradient_checkpointing": True,
        "model": {
            "in_dim": IN_CHANNELS,
            "out_dim": OUT_CHANNELS,
            "ref": 8,
            "n_hidden": 96,
            "n_layers": 4,
            "n_heads": 8,
            "dropout": 0.0,
            "mlp_ratio": 4,
            "act": "gelu",
            "upsample_factor": [1, 1],
            "model_divisor": 1,
        },
    },
    "MWT2d": {
        "slug": "mwt2d",
        "status": "dry_run_required",
        "batch_size": 8,
        "eval_batch_size": 8,
        "use_amp": False,
        "gradient_checkpointing": False,
        "model": {
            "hidden_dim": 96,
            "k": 6,
            "n_layers": 4,
            "c": 1,
            "alpha": 2,
            "L": 0,
            "base": "legendre",
            "act": "gelu",
            "upsample_factor": [1, 1],
            "model_divisor": 1,
        },
    },
    "Swin_Transformer": {
        "slug": "swin_transformer",
        "status": "dry_run_required",
        "batch_size": 16,
        "eval_batch_size": 16,
        "use_amp": True,
        "gradient_checkpointing": True,
        "model": {
            "n_hidden": 96,
            "n_layers": 3,
            "depth": 2,
            "num_heads": 4,
            "window_size": 8,
            "mlp_ratio": 4.0,
            "qkv_bias": True,
            "qk_scale": None,
            "drop_rate": 0.0,
            "attn_drop_rate": 0.0,
            "drop_path_rate": 0.1,
            "act": "gelu",
            "upsample_factor": [1, 1],
            "model_divisor": 8,
        },
    },
    "SRNO": {
        "slug": "srno_restoration",
        "status": "needs_adapter",
        "note": "SRNO has a residual grid_sample path that assumes input/output channel counts match; 35->3 needs an adapter.",
    },
    "HiNOTE": {
        "slug": "hinote_restoration",
        "status": "needs_adapter",
        "note": "HiNOTE residual grid_sample path assumes input/output channel counts match; 35->3 needs an adapter.",
    },
    "DDPM": {
        "slug": "ddpm",
        "status": "phase2_diffusion",
        "note": "Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.",
    },
    "SR3": {
        "slug": "sr3",
        "status": "phase2_diffusion",
        "note": "Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.",
    },
    "MG-DDPM": {
        "slug": "mg_ddpm",
        "status": "phase2_diffusion",
        "note": "Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.",
    },
    "ReMiG": {
        "slug": "remig",
        "status": "phase2_diffusion",
        "note": "Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.",
    },
}


def yaml_safe_dump(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def json_dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_common_config(
    *,
    model_name: str,
    model_slug: str,
    model_overrides: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    model_divisor = int(model_overrides.pop("model_divisor", 1))
    model_cfg = {
        "name": model_name,
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "sparse_known_constraint": True,
        "sparse_known_constraint_train": False,
        "sparse_known_value_channels": SPARSE_VALUE_CHANNELS,
        "sparse_known_mask_channel": MASK_CHANNEL,
    }
    model_cfg.update(model_overrides)

    config = {
        "model": model_cfg,
        "data": {
            "name": "OceanNPY",
            "data_path": "/home/yc/CVPR26/DiffSR/NavierStokes_V1e-5_N1200_T20.mat",
            "dataset_root": str(args.dataset_root),
            "dyn_vars": HR_VARS,
            "hr_dyn_vars": HR_VARS,
            "lr_dyn_vars": LR_VARS,
            "temporal_window": TEMPORAL_WINDOW,
            "temporal_stride": 1,
            "temporal_boundary": "clamp",
            "sample_factor": 1,
            "shape": [200, 150],
            "patch_size": args.patch_size,
            "auto_patch": True,
            "model_divisor": model_divisor,
            "train_batchsize": args.batch_size,
            "eval_batchsize": args.eval_batch_size,
            "train_ratio": 0.8,
            "valid_ratio": 0.1,
            "test_ratio": 0.1,
            "subset": False,
            "subset_ratio": 0.1,
            "normalize": False,
            "normalizer_type": "none",
            "num_workers": args.num_workers,
            "residual_source_channels": INTERP_VALUE_CHANNELS,
        },
        "train": {
            "random_seed": 42,
            "cuda": True,
            "device": args.device,
            "epochs": args.epochs,
            "patience": -1,
            "eval_freq": args.eval_freq,
            "saving_best": True,
            "load_ckpt": False,
            "ckpt_path": "",
            "saving_ckpt": True,
            "ckpt_freq": args.ckpt_freq,
            "ckpt_max": 5,
            "distribute": False,
            "distribute_mode": "DP",
            "device_ids": [args.device],
            "seed": 42,
            "use_amp": args.use_amp,
            "gradient_checkpointing": args.gradient_checkpointing,
            "nan_guard": True,
        },
        "optimize": {
            "optimizer": "AdamW",
            "lr": args.lr,
            "weight_decay": 0.001,
            "grad_clip": 1.0,
            "loss_mask_mode": "active_missing",
            "loss_mask_observed_channel": MASK_CHANNEL,
            "loss_active_threshold": 0.005,
            "loss": {
                "l1": 1.0,
                "gradient_l1": 0.1,
                "peak_l1": 1.0,
                "peak_boost": 4.0,
                "peak_quantile": 0.9,
                "observed_l1": 0.2,
                "magnitude_l1": 0.1,
            },
        },
        "schedule": {
            "scheduler": "StepLR",
            "step_size": 300,
            "gamma": 0.5,
        },
        "log": {
            "verbose": True,
            "log": True,
            "log_dir": str(args.log_root / model_slug),
            "wandb": False,
            "wandb_project": f"OceanSR-{TASK_NAME}-{model_slug}",
        },
    }
    return config


def build_config_for_model(model_name: str, spec: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    per_model_args = deepcopy(args)
    per_model_args.batch_size = int(spec.get("batch_size", args.batch_size))
    per_model_args.eval_batch_size = int(spec.get("eval_batch_size", args.eval_batch_size))
    per_model_args.use_amp = bool(spec.get("use_amp", args.use_amp))
    per_model_args.gradient_checkpointing = bool(
        spec.get("gradient_checkpointing", args.gradient_checkpointing)
    )
    per_model_args.lr = float(spec.get("lr", args.lr))
    return build_common_config(
        model_name=model_name,
        model_slug=spec["slug"],
        model_overrides=deepcopy(spec.get("model", {})),
        args=per_model_args,
    )


def write_readme(path: Path, manifest: dict[str, Any]) -> None:
    ready = [m for m in manifest["models"] if m["status"] in {"ready", "dry_run_required"}]
    needs = [m for m in manifest["models"] if m["status"] not in {"ready", "dry_run_required"}]
    lines = [
        "# Bohai XYZ Sparse-Mask 2x Baseline Partition",
        "",
        "This directory is an isolated config partition for the same-grid Bohai sparse reconstruction task.",
        "It does not overwrite the existing Vz, 4x, or ResShift experiment configs.",
        "",
        "## Task",
        "",
        "- Dataset: `/data/Bohai_Sea/process_data_sparsemask_2x`",
        "- Input: 5 temporal frames of `Vx_sparse,Vx_interp,Vy_sparse,Vy_interp,Vz_sparse,Vz_interp,mask_observed`",
        "- Input channels: `35`",
        "- Output: center-frame `Vx,Vy,Vz`",
        "- Spatial shape: `200 x 150`; training patch: `64 x 64`",
        "- Loss mask: `active_missing` using center-frame `mask_observed` channel `20`",
        "- Known-point constraint: center sparse channels `[14,16,18]`, mask channel `20`",
        "",
        "## Generated Baselines",
        "",
    ]
    for item in ready:
        lines.append(
            f"- `{item['model']}`: `{Path(item['config']).name}`; status `{item['status']}`; "
            f"log `{item['log_dir']}`"
        )
    if needs:
        lines.extend(["", "## Deferred / Needs Adapter", ""])
        for item in needs:
            lines.append(f"- `{item['model']}`: `{item['status']}`. {item.get('note', '')}")
    lines.extend(
        [
            "",
            "## Commands",
            "",
            "Validate generated YAML and key sparse-mask fields:",
            "",
            "```bash",
            "python Ocean-Agent-SDK_core/scripts/check_bohai_xyz_sparsemask2x_baselines.py",
            "```",
            "",
            "Dry-run model construction and forward shapes:",
            "",
            "```bash",
            "conda run -n pytorch python Ocean-Agent-SDK_core/scripts/check_bohai_xyz_sparsemask2x_baselines.py --dry-run",
            "```",
            "",
            "Run sanity training for one model:",
            "",
            "```bash",
            "Ocean-Agent-SDK_core/scripts/run_bohai_xyz_sparsemask2x_baseline_sanity.sh unet2d 0",
            "```",
            "",
            "Run full training for one model:",
            "",
            "```bash",
            "Ocean-Agent-SDK_core/scripts/run_bohai_xyz_sparsemask2x_baseline_full.sh unet2d 0",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate isolated Bohai XYZ sparse-mask 2x baseline configs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Ocean-Agent-SDK_core/configs/bohai_xyz_2x/baselines_xyz_sparsemask2x"),
    )
    parser.add_argument("--dataset-root", type=Path, default=Path(DATASET_ROOT))
    parser.add_argument("--log-root", type=Path, default=Path(OUTPUT_ROOT))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval-freq", type=int, default=25)
    parser.add_argument("--ckpt-freq", type=int, default=25)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generated: list[dict[str, Any]] = []
    for model_name, spec in MODEL_SPECS.items():
        item = {
            "model": model_name,
            "slug": spec["slug"],
            "status": spec["status"],
            "note": spec.get("note", ""),
        }
        if spec["status"] in {"ready", "dry_run_required"}:
            config = build_config_for_model(model_name, spec, args)
            config_path = args.output_dir / f"{TASK_NAME}_{spec['slug']}_200ep.yaml"
            yaml_safe_dump(config_path, config)
            item.update(
                {
                    "config": str(config_path),
                    "log_dir": config["log"]["log_dir"],
                    "batch_size": config["data"]["train_batchsize"],
                    "eval_batch_size": config["data"]["eval_batchsize"],
                    "use_amp": config["train"]["use_amp"],
                    "gradient_checkpointing": config["train"]["gradient_checkpointing"],
                }
            )
        generated.append(item)

    manifest = {
        "task": TASK_NAME,
        "dataset_root": str(args.dataset_root),
        "output_dir": str(args.output_dir),
        "log_root": str(args.log_root),
        "input_channels": IN_CHANNELS,
        "output_channels": OUT_CHANNELS,
        "temporal_window": TEMPORAL_WINDOW,
        "channels_per_frame": CHANNELS_PER_FRAME,
        "center_sparse_value_channels": SPARSE_VALUE_CHANNELS,
        "center_interp_value_channels": INTERP_VALUE_CHANNELS,
        "center_mask_channel": MASK_CHANNEL,
        "hr_vars": HR_VARS,
        "lr_vars": LR_VARS,
        "models": generated,
    }
    json_dump(args.output_dir / "manifest.json", manifest)
    write_readme(args.output_dir / "README.md", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
