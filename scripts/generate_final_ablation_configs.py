#!/usr/bin/env python3
"""Generate the clean final-model ablation configurations."""

from __future__ import annotations

import argparse
import copy
from collections import OrderedDict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = (
    ROOT / "configs" / "nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml"
)
DEFAULT_OUTPUT = ROOT / "configs" / "ablation"

CONDITION_CHANNELS = ["x_norm", "y_norm", "t_norm"]
SPATIAL_MODEL_PARAMS = {
    "image_size": 64,
    "in_channels": 3,
    "model_channels": 96,
    "out_channels": 3,
    "num_res_blocks": [2, 2, 2, 2],
    "attention_resolutions": [32, 16, 8, 4],
    "dropout": 0,
    "channel_mult": [1, 2, 2, 4],
    "dims": 2,
    "swin_depth": 2,
    "swin_embed_dim": 96,
    "use_scale_shift_norm": True,
    "cond_lq": True,
    "cond_mask": False,
    "lq_size": 64,
    "lq_channels": 6,
}


def _set_conditioning(config: dict, channels: list[str]) -> None:
    config["data"]["condition_channels"] = list(channels)
    config["wavelet"]["auxiliary_channels"] = list(
        range(3, 3 + len(channels))
    )
    params = config["resshift"]["model"]["params"]
    params["wavelet_aux_channels"] = len(channels)
    params["lq_channels"] = 12 + len(channels)


def _simplified_reference(base: dict) -> dict:
    config = copy.deepcopy(base)
    # DataLoader batch size is per DDP rank: 16 x 6 GPUs = global batch 96.
    config["data"]["train_batchsize"] = 16
    config["data"]["eval_batchsize"] = 96
    config["model"]["name"] = "WaveletResshift"
    config["model"]["in_channels"] = 3
    config["model"]["out_channels"] = 3
    config["resshift"]["model"]["target"] = (
        "models.resshift.models.unet.UNetModelSwinWavelet"
    )

    params = config["resshift"]["model"]["params"]
    params.update(
        {
            "image_size": 32,
            "in_channels": 12,
            "out_channels": 12,
            "lq_size": 32,
            "wavelet_channels_per_band": 3,
        }
    )
    for key in list(params):
        if key.startswith("enable_") or key.startswith("wavefront_"):
            params.pop(key)
    config.pop("wavefront_v4", None)
    config["optimize"]["loss"] = {
        "l1": 1.0,
        "gradient_l1": 0.0,
        "fft_hf_l1": 0.0,
    }
    config["wavelet"].update(
        {
            "amplitude_weight": 0.0,
            "band_weights": [1.0, 1.5, 1.5, 1.35],
            "direct_aux_weights": True,
            "physical_channels": [0, 1, 2],
            "pixel_weight": 1.0,
            "relative_l2_weight": 0.1,
            "sobolev_relative_weight": 0.0,
        }
    )
    _set_conditioning(config, CONDITION_CHANNELS)

    config["train"]["epochs"] = 410
    config["train"]["random_seed"] = 42
    config["train"]["seed"] = 42
    config["schedule"]["step_size"] = 205
    return config


def _vanilla_resshift_reference(full: dict) -> dict:
    config = copy.deepcopy(full)
    _set_conditioning(config, [])
    config["model"]["name"] = "Resshift"
    config["model"]["in_channels"] = 3
    config["model"]["out_channels"] = 3
    config["model"]["resshift_lq_channels"] = [0, 1, 2]
    config["model"]["resshift_diffusion_y_channels"] = [0, 1, 2]
    config["resshift"]["model"]["target"] = (
        "models.resshift.models.unet.UNetModelSwin"
    )
    params = copy.deepcopy(SPATIAL_MODEL_PARAMS)
    params["lq_channels"] = 3
    config["resshift"]["model"]["params"] = params
    config.pop("wavelet", None)
    config.pop("wavefront_v4", None)
    return config


def build_variants(base: dict) -> OrderedDict[str, dict]:
    full = _simplified_reference(base)
    variants: OrderedDict[str, dict] = OrderedDict()
    variants["final_full"] = copy.deepcopy(full)
    variants["final_vanilla_resshift"] = _vanilla_resshift_reference(full)

    no_aux = copy.deepcopy(full)
    _set_conditioning(no_aux, [])
    variants["final_no_aux"] = no_aux

    uniform = copy.deepcopy(full)
    uniform["wavelet"]["band_weights"] = [1.0, 1.0, 1.0, 1.0]
    variants["final_uniform_mse"] = uniform

    no_relative = copy.deepcopy(full)
    no_relative["wavelet"]["relative_l2_weight"] = 0.0
    variants["final_no_relative_l2"] = no_relative

    no_physical = copy.deepcopy(full)
    no_physical["wavelet"]["pixel_weight"] = 0.0
    variants["final_no_physical_l1"] = no_physical

    return variants


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    base = yaml.safe_load(args.base.read_text(encoding="utf-8"))
    variants = build_variants(base)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, config in variants.items():
        output = args.output_dir / f"{name}.yaml"
        output.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        print(output.resolve())


if __name__ == "__main__":
    main()
