#!/usr/bin/env python3
"""Preview Bohai non-sparse LR generation methods before model training.

This script samples a few Bohai AVS frames, creates LR fields with one or more
downsampling methods, upsamples them back to HR size, and writes side-by-side
figures plus a metrics CSV. It is intentionally model-free: the goal is to see
what the data processing step itself destroys or preserves.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np


METHODS = ("block_mean", "point", "anti_alias_point")
COMPONENT_TO_SOURCE = {"Vx": "X", "Vy": "Y", "Vz": "Z"}


def load_preprocess_module(repo_root: Path):
    script_path = (
        repo_root
        / "Ocean-Agent-SDK_core"
        / "scripts"
        / "preprocess_bohai_wave_xyz.py"
    )
    spec = importlib.util.spec_from_file_location("preprocess_bohai_wave_xyz", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import preprocessing script from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resize_to_hr(lr: np.ndarray, hr_shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize LR to HR shape, with a nearest fallback if scipy is absent."""
    try:
        from scipy.ndimage import zoom

        factors = (hr_shape[0] / lr.shape[0], hr_shape[1] / lr.shape[1])
        resized = zoom(lr, factors, order=1)
        return resized[: hr_shape[0], : hr_shape[1]].astype(np.float32, copy=False)
    except Exception:
        scale_h = max(1, int(round(hr_shape[0] / lr.shape[0])))
        scale_w = max(1, int(round(hr_shape[1] / lr.shape[1])))
        resized = np.repeat(np.repeat(lr, scale_h, axis=0), scale_w, axis=1)
        return resized[: hr_shape[0], : hr_shape[1]].astype(np.float32, copy=False)


def ssim_or_nan(hr: np.ndarray, pred: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity

        data_range = float(np.nanmax(hr) - np.nanmin(hr))
        if data_range <= 0:
            return float("nan")
        return float(structural_similarity(hr, pred, data_range=data_range))
    except Exception:
        return float("nan")


def compute_metrics(hr: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(hr) & np.isfinite(pred)
    if not np.any(finite):
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "psnr": float("nan"),
            "ssim": float("nan"),
            "peak_ratio": float("nan"),
        }
    diff = pred[finite] - hr[finite]
    mse = float(np.mean(np.square(diff)))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    data_range = float(np.nanmax(hr[finite]) - np.nanmin(hr[finite]))
    psnr = 20.0 * math.log10(data_range / rmse) if rmse > 0 and data_range > 0 else float("inf")
    hr_peak = float(np.nanmax(np.abs(hr[finite])))
    pred_peak = float(np.nanmax(np.abs(pred[finite])))
    peak_ratio = pred_peak / hr_peak if hr_peak > 0 else float("nan")
    return {
        "rmse": rmse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim_or_nan(hr, pred),
        "peak_ratio": peak_ratio,
    }


def robust_limits(arrays: Iterable[np.ndarray], percentile: float) -> tuple[float, float]:
    values = np.concatenate([array[np.isfinite(array)].ravel() for array in arrays])
    if values.size == 0:
        return -1.0, 1.0
    limit = float(np.percentile(np.abs(values), percentile))
    if limit <= 0:
        limit = float(np.max(np.abs(values))) or 1.0
    return -limit, limit


def plot_preview(
    output_path: Path,
    title: str,
    hr: np.ndarray,
    rows: list[dict[str, object]],
    value_percentile: float,
    error_percentile: float,
) -> None:
    import matplotlib.pyplot as plt

    value_limits = robust_limits([hr] + [row["upsampled"] for row in rows], value_percentile)
    error_limits = robust_limits([np.abs(row["upsampled"] - hr) for row in rows], error_percentile)
    error_vmax = max(abs(error_limits[0]), abs(error_limits[1]))

    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(10.5, 3.0 * len(rows)),
        constrained_layout=True,
    )
    if len(rows) == 1:
        axes = np.asarray([axes])

    for row_index, row in enumerate(rows):
        method = str(row["method"])
        upsampled = row["upsampled"]
        error = np.abs(upsampled - hr)

        im0 = axes[row_index, 0].imshow(hr, cmap="RdBu_r", vmin=value_limits[0], vmax=value_limits[1])
        axes[row_index, 0].set_title("HR reference")
        axes[row_index, 0].set_ylabel(method)

        axes[row_index, 1].imshow(upsampled, cmap="RdBu_r", vmin=value_limits[0], vmax=value_limits[1])
        axes[row_index, 1].set_title("LR upsampled")

        im2 = axes[row_index, 2].imshow(error, cmap="magma", vmin=0.0, vmax=error_vmax)
        axes[row_index, 2].set_title("|upsampled - HR|")

        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])

    fig.suptitle(title, fontsize=12)
    fig.colorbar(im0, ax=axes[:, :2], shrink=0.82, location="right", label="velocity")
    fig.colorbar(im2, ax=axes[:, 2], shrink=0.82, location="right", label="absolute error")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Bohai non-sparse downsampling methods on a few frames."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/data/Bohai_Sea/To_ZGT_wave_movie"),
        help="Bohai source root, either /data/Bohai_Sea or /data/Bohai_Sea/To_ZGT_wave_movie.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/downsample_preview"),
        help="Directory for preview figures and metrics.csv.",
    )
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--component", choices=sorted(COMPONENT_TO_SOURCE), default="Vz")
    parser.add_argument("--max-cases", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=3)
    parser.add_argument("--point-offset", type=int)
    parser.add_argument("--anti-alias-sigma", type=float)
    parser.add_argument("--anti-alias-truncate", type=float, default=3.0)
    parser.add_argument("--value-percentile", type=float, default=99.5)
    parser.add_argument("--error-percentile", type=float, default=99.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    preprocess = load_preprocess_module(repo_root)

    source_root = preprocess.resolve_source_root(args.source_root)
    if not source_root.is_dir():
        raise FileNotFoundError(f"source root not found: {source_root}")

    point_offset = args.point_offset
    if point_offset is None:
        point_offset = args.scale // 2
    anti_alias_sigma = args.anti_alias_sigma
    if anti_alias_sigma is None:
        anti_alias_sigma = args.scale / 2.0

    samples, _, discovery = preprocess.discover_samples(
        source_root=source_root,
        train_ratio=0.8,
        valid_ratio=0.1,
        max_cases=args.max_cases,
        max_frames=args.max_frames,
    )
    samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("no samples discovered")

    metrics_rows: list[dict[str, object]] = []
    source_component = COMPONENT_TO_SOURCE[args.component]

    for sample in samples:
        method_rows: list[dict[str, object]] = []
        geometry = preprocess.read_geometry(
            Path(sample.component_paths[source_component]),
            args.scale,
            "block_mean",
            point_offset,
            anti_alias_sigma,
            args.anti_alias_truncate,
        )
        preprocess.init_worker(
            geometry.node_count,
            geometry.scalar_skip_rows,
            geometry.grid_shape,
            geometry.crop,
            geometry.flat_indices,
            args.scale,
            "block_mean",
            point_offset,
            anti_alias_sigma,
            args.anti_alias_truncate,
            "regular",
            42,
            str(args.output_dir),
        )
        hr = preprocess.read_scalar_grid(sample.component_paths[source_component])

        for method in args.methods:
            lr = preprocess.downsample_2d(
                hr,
                args.scale,
                method,
                point_offset,
                anti_alias_sigma,
                args.anti_alias_truncate,
            )
            upsampled = resize_to_hr(lr, hr.shape)
            metrics = compute_metrics(hr, upsampled)
            metrics_row = {
                "case_name": sample.case_name,
                "frame_number": sample.frame_number,
                "component": args.component,
                "scale": args.scale,
                "method": method,
                "hr_shape": f"{hr.shape[0]}x{hr.shape[1]}",
                "lr_shape": f"{lr.shape[0]}x{lr.shape[1]}",
                **metrics,
            }
            metrics_rows.append(metrics_row)
            method_rows.append({"method": method, "upsampled": upsampled})

        figure_name = f"{sample.output_stem}_{args.component}_scale{args.scale}.png"
        plot_preview(
            args.output_dir / "figures" / figure_name,
            f"{sample.case_name} frame {sample.frame_number:06d} {args.component} scale {args.scale}",
            hr,
            method_rows,
            args.value_percentile,
            args.error_percentile,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(metrics_rows[0]))
        writer.writeheader()
        writer.writerows(metrics_rows)

    print(f"source_root: {source_root}")
    print(f"samples_per_split: {discovery['samples_per_split']}")
    print(f"wrote: {metrics_path}")
    print(f"figures: {args.output_dir / 'figures'}")


if __name__ == "__main__":
    main()
