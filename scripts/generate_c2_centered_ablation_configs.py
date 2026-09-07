#!/usr/bin/env python3
"""Generate controlled ablations around the no-wavefront V5 reference."""

from __future__ import annotations

import argparse
import copy
from collections import OrderedDict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "configs" / "ablation" / "c2_no_wavefront.yaml"
DEFAULT_OUTPUT = ROOT / "configs" / "ablation"

ALL_CONDITIONS = [
    "x_norm",
    "y_norm",
    "t_norm",
    "source_dx_norm",
    "source_dy_norm",
    "source_r_norm",
]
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
    "lq_channels": 9,
}


def _set_runtime(config: dict) -> None:
    # The old reference used 2 ranks x 64 samples. Four ranks x 32 samples
    # preserves its global batch size while enabling two concurrent lanes.
    config["data"]["train_batchsize"] = 32
    config["data"]["num_workers"] = 4
    config["train"]["device_ids"] = [0, 1, 2, 3]
    config["train"]["world_size"] = 4
    config["train"]["epochs"] = 400
    config["train"]["seed"] = 42
    config["train"]["random_seed"] = 42


def _set_conditioning(config: dict, channels: list[str]) -> None:
    config["data"]["condition_channels"] = list(channels)
    config["wavelet"]["auxiliary_channels"] = list(
        range(3, 3 + len(channels))
    )
    params = config["resshift"]["model"]["params"]
    params["wavelet_aux_channels"] = len(channels)
    params["lq_channels"] = 12 + len(channels)


def _spatial_variant(reference: dict) -> dict:
    config = copy.deepcopy(reference)
    config["model"]["name"] = "Resshift"
    config["model"]["in_channels"] = 3
    config["model"]["out_channels"] = 3
    config["model"]["resshift_lq_channels"] = list(range(9))
    config["model"]["resshift_diffusion_y_channels"] = [0, 1, 2]
    config["resshift"]["model"]["target"] = (
        "models.resshift.models.unet.UNetModelSwin"
    )
    config["resshift"]["model"]["params"] = copy.deepcopy(
        SPATIAL_MODEL_PARAMS
    )
    config.pop("wavelet", None)
    config.pop("wavefront_v4", None)
    return config


def build_variants(base: dict) -> OrderedDict[str, dict]:
    reference = copy.deepcopy(base)
    _set_runtime(reference)

    variants: OrderedDict[str, dict] = OrderedDict()
    variants["nw_spatial"] = _spatial_variant(reference)

    no_aux = copy.deepcopy(reference)
    _set_conditioning(no_aux, [])
    variants["nw_no_aux"] = no_aux

    no_source_geometry = copy.deepcopy(reference)
    _set_conditioning(
        no_source_geometry,
        ["x_norm", "y_norm", "t_norm"],
    )
    variants["nw_no_source_geometry"] = no_source_geometry

    no_structure_losses = copy.deepcopy(reference)
    no_structure_losses["wavefront_v4"].update(
        {
            "phase_weight": 0.0,
            "coherence_weight": 0.0,
            "polarization_weight": 0.0,
        }
    )
    variants["nw_no_structure_losses"] = no_structure_losses

    uniform_wavelet_loss = copy.deepcopy(reference)
    uniform_wavelet_loss["wavelet"].update(
        {
            "band_weights": [1.0, 1.0, 1.0, 1.0],
            "relative_l2_weight": 0.0,
            "amplitude_weight": 0.0,
        }
    )
    variants["nw_uniform_wavelet_loss"] = uniform_wavelet_loss

    no_physical_l1 = copy.deepcopy(reference)
    no_physical_l1["wavelet"]["pixel_weight"] = 0.0
    variants["nw_no_physical_l1"] = no_physical_l1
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
