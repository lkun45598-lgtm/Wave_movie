#!/usr/bin/env python3
"""Create the wavelet arm of the strict pixel-vs-wavelet efficiency pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("configs/ablation/full.yaml"),
        help="full Wavelet-ResShift YAML used as the structural template",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/ablation/efficiency_wavelet_resshift.yaml"),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.base.read_text(encoding="utf-8"))

    # Keep the original six conditioning channels in both arms.
    cfg["data"]["condition_channels"] = [
        "x_norm",
        "y_norm",
        "t_norm",
        "source_dx_norm",
        "source_dy_norm",
        "source_r_norm",
    ]

    # This arm differs from the spatial arm only by the one-level Haar
    # representation.  Disable every optional wavefront/mixer path.
    params = cfg["resshift"]["model"]["params"]
    params.update(
        {
            "enable_bottleneck_attention": False,
            "enable_direction_bias": False,
            "enable_direction_gate": False,
            "enable_joint_mixers": False,
            "enable_wavefront_attention": False,
            "image_size": 32,
            "in_channels": 12,
            "lq_channels": 18,
            "lq_size": 32,
            "wavelet_aux_channels": 6,
            "wavelet_channels_per_band": 3,
        }
    )
    cfg["model"]["name"] = "WaveletResshiftV4"
    cfg["model"]["in_channels"] = 3
    cfg["model"]["out_channels"] = 3

    cfg["wavefront_v4"].update(
        {
            "coherence_weight": 0.0,
            "phase_weight": 0.0,
            "polarization_weight": 0.0,
        }
    )
    cfg["wavelet"].update(
        {
            "amplitude_weight": 0.0,
            "auxiliary_channels": [3, 4, 5, 6, 7, 8],
            "band_weights": [1.0, 1.0, 1.0, 1.0],
            "direct_aux_weights": True,
            "physical_channels": [0, 1, 2],
            "relative_l2_weight": 0.0,
            "sobolev_relative_weight": 0.0,
        }
    )

    cfg["train"]["epochs"] = 100
    cfg["train"]["distribute"] = False
    cfg["train"]["device_ids"] = [0]
    cfg["train"]["world_size"] = 1
    cfg["log"]["log_dir"] = "outputs/efficiency_wavelet_resshift"
    cfg["train"]["saving_name"] = "efficiency_wavelet_resshift"
    cfg["train"]["saving_path"] = "outputs/efficiency_wavelet_resshift"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
