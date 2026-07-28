#!/usr/bin/env python3
"""Evaluate 4x Bohai downsampling choices before training.

The key question is whether the LR construction itself destroys wavefront and
peak structure. This script compares:

- block_mean
- anti_alias_point
- direct point sampling for all 4x4 phase offsets

It writes summary CSV files and optional Vx/Vy/Vz figures. Direct point
sampling produces a compact LR grid; it does not keep blank pixels on the HR
grid.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


COMPONENT_TO_SOURCE = {"Vx": "X", "Vy": "Y", "Vz": "Z"}
COMPONENTS = ("Vx", "Vy", "Vz")


def load_preprocess_module(repo_root: Path):
    script_path = repo_root / "Ocean-Agent-SDK_core/scripts/preprocess_bohai_wave_xyz.py"
    spec = importlib.util.spec_from_file_location("preprocess_bohai_wave_xyz_eval", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resize_to_hr(lr: np.ndarray, hr_shape: tuple[int, int], mode: str) -> np.ndarray:
    try:
        from scipy.ndimage import zoom

        order = 0 if mode == "nearest" else 1
        factors = (hr_shape[0] / lr.shape[0], hr_shape[1] / lr.shape[1])
        out = zoom(lr, factors, order=order)
        return out[: hr_shape[0], : hr_shape[1]].astype(np.float32, copy=False)
    except Exception:
        scale_h = max(1, int(round(hr_shape[0] / lr.shape[0])))
        scale_w = max(1, int(round(hr_shape[1] / lr.shape[1])))
        out = np.repeat(np.repeat(lr, scale_h, axis=0), scale_w, axis=1)
        return out[: hr_shape[0], : hr_shape[1]].astype(np.float32, copy=False)


def ssim_or_nan(hr: np.ndarray, pred: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity

        data_range = float(np.nanmax(hr) - np.nanmin(hr))
        if data_range <= 0:
            return float("nan")
        return float(structural_similarity(hr, pred, data_range=data_range))
    except Exception:
        return float("nan")


def metrics(hr: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(hr) & np.isfinite(pred)
    if not np.any(finite):
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "psnr": float("nan"),
            "ssim": float("nan"),
            "peak_ratio": float("nan"),
            "top1pct_recall": float("nan"),
            "top5pct_recall": float("nan"),
        }
    hr_f = hr[finite]
    pred_f = pred[finite]
    diff = pred_f - hr_f
    mse = float(np.mean(np.square(diff)))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    data_range = float(np.nanmax(hr_f) - np.nanmin(hr_f))
    psnr = 20.0 * math.log10(data_range / rmse) if rmse > 0 and data_range > 0 else float("inf")
    hr_abs = np.abs(hr_f)
    pred_abs = np.abs(pred_f)
    hr_peak = float(np.max(hr_abs))
    pred_peak = float(np.max(pred_abs))

    def recall_at(percentile: float) -> float:
        hr_thr = float(np.percentile(hr_abs, percentile))
        pred_thr = float(np.percentile(pred_abs, percentile))
        hr_mask = hr_abs >= hr_thr
        pred_mask = pred_abs >= pred_thr
        denom = int(np.sum(hr_mask))
        if denom == 0:
            return float("nan")
        return float(np.sum(hr_mask & pred_mask) / denom)

    return {
        "rmse": rmse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim_or_nan(hr, pred),
        "peak_ratio": pred_peak / hr_peak if hr_peak > 0 else float("nan"),
        "top1pct_recall": recall_at(99.0),
        "top5pct_recall": recall_at(95.0),
    }


def robust_symmetric_limit(arrays: list[np.ndarray], percentile: float) -> float:
    finite_values = []
    for array in arrays:
        finite = array[np.isfinite(array)]
        if finite.size:
            finite_values.append(np.abs(finite).ravel())
    if not finite_values:
        return 1.0
    values = np.concatenate(finite_values)
    limit = float(np.percentile(values, percentile))
    return limit if limit > 0 else float(np.max(values) or 1.0)


def plot_xyz_sample(
    output_path: Path,
    sample_title: str,
    hr_fields: dict[str, np.ndarray],
    up_fields: dict[str, np.ndarray],
    lr_fields: dict[str, np.ndarray],
    value_percentile: float,
    error_percentile: float,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(COMPONENTS),
        4,
        figsize=(13.5, 8.0),
        constrained_layout=True,
    )
    last_field_image = None
    last_error_image = None
    for row_index, component in enumerate(COMPONENTS):
        hr = hr_fields[component]
        up = up_fields[component]
        lr = lr_fields[component]
        err = np.abs(up - hr)
        value_limit = robust_symmetric_limit([hr, up], value_percentile)
        error_limit = robust_symmetric_limit([err], error_percentile)

        panels = [
            ("HR", hr, "RdBu_r", -value_limit, value_limit),
            ("4x point LR", lr, "RdBu_r", -value_limit, value_limit),
            ("LR -> HR", up, "RdBu_r", -value_limit, value_limit),
            ("|LR->HR - HR|", err, "magma", 0.0, error_limit),
        ]
        for col_index, (title, image, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row_index, col_index]
            im = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            if row_index == 0:
                ax.set_title(title, fontsize=10)
            if col_index == 0:
                ax.set_ylabel(component, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_index < 3:
                last_field_image = im
            else:
                last_error_image = im

    fig.suptitle(sample_title, fontsize=12)
    if last_field_image is not None:
        fig.colorbar(last_field_image, ax=axes[:, :3], shrink=0.85, location="right", label="velocity")
    if last_error_image is not None:
        fig.colorbar(last_error_image, ax=axes[:, 3], shrink=0.85, location="right", label="absolute error")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]], group_keys: tuple[str, ...]) -> list[dict[str, object]]:
    metric_names = ["rmse", "mae", "psnr", "ssim", "peak_ratio", "top1pct_recall", "top5pct_recall"]
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[name] for name in group_keys)
        grouped.setdefault(key, []).append(row)
    summary_rows = []
    for key, group in sorted(grouped.items(), key=lambda item: item[0]):
        out = {name: value for name, value in zip(group_keys, key)}
        out["count"] = len(group)
        for metric_name in metric_names:
            values = np.asarray([float(row[metric_name]) for row in group], dtype=np.float64)
            values = values[np.isfinite(values)]
            out[f"{metric_name}_mean"] = float(values.mean()) if values.size else float("nan")
            out[f"{metric_name}_median"] = float(np.median(values)) if values.size else float("nan")
        summary_rows.append(out)
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Bohai 4x LR downsampling policies.")
    parser.add_argument("--source-root", type=Path, default=Path("/data/Bohai_Sea/To_ZGT_wave_movie"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/downsampling_policy_eval"))
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument(
        "--sample-strategy",
        choices=("first", "even"),
        default="even",
        help="first takes the first samples after discovery; even spreads samples over the discovered list.",
    )
    parser.add_argument("--upsample-mode", choices=("bilinear", "nearest"), default="bilinear")
    parser.add_argument("--plot-samples", type=int, default=6)
    parser.add_argument("--value-percentile", type=float, default=99.0)
    parser.add_argument("--error-percentile", type=float, default=99.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    preprocess = load_preprocess_module(repo_root)
    source_root = preprocess.resolve_source_root(args.source_root)
    if not source_root.is_dir():
        raise FileNotFoundError(f"source root not found: {source_root}")

    samples, _, discovery = preprocess.discover_samples(
        source_root,
        train_ratio=0.8,
        valid_ratio=0.1,
        max_cases=args.max_cases,
        max_frames=args.max_frames,
    )
    if len(samples) > args.max_samples:
        if args.sample_strategy == "even":
            sample_indices = np.linspace(0, len(samples) - 1, args.max_samples, dtype=np.int64)
            samples = [samples[int(index)] for index in sample_indices]
        else:
            samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("no samples discovered")

    rows: list[dict[str, object]] = []
    plotted = 0
    for sample in samples:
        geometry = preprocess.read_geometry(
            Path(sample.component_paths["X"]),
            args.scale,
            "point",
            0,
            args.scale / 2.0,
            3.0,
        )
        preprocess.init_worker(
            geometry.node_count,
            geometry.scalar_skip_rows,
            geometry.grid_shape,
            geometry.crop,
            geometry.flat_indices,
            args.scale,
            "point",
            0,
            args.scale / 2.0,
            3.0,
            "regular",
            42,
            str(args.output_dir),
        )

        hr_fields = {
            component: preprocess.read_scalar_grid(sample.component_paths[source_component])
            for component, source_component in COMPONENT_TO_SOURCE.items()
        }

        candidates: list[tuple[str, int | None, int | None, dict[str, np.ndarray]]] = []
        for row_offset in range(args.scale):
            for col_offset in range(args.scale):
                lr_fields = {
                    component: hr[row_offset:: args.scale, col_offset:: args.scale].astype(np.float32, copy=True)
                    for component, hr in hr_fields.items()
                }
                candidates.append((f"point_r{row_offset}_c{col_offset}", row_offset, col_offset, lr_fields))

        block_lr = {
            component: preprocess.downsample_2d(hr, args.scale, "block_mean", 0, args.scale / 2.0, 3.0)
            for component, hr in hr_fields.items()
        }
        aa_lr = {
            component: preprocess.downsample_2d(hr, args.scale, "anti_alias_point", args.scale // 2, args.scale / 2.0, 3.0)
            for component, hr in hr_fields.items()
        }
        candidates.append(("block_mean", None, None, block_lr))
        candidates.append(("anti_alias_point_center", args.scale // 2, args.scale // 2, aa_lr))

        best_point_name = None
        best_score = math.inf
        best_plot_payload = None

        for method, row_offset, col_offset, lr_fields in candidates:
            up_fields = {
                component: resize_to_hr(lr, hr_fields[component].shape, args.upsample_mode)
                for component, lr in lr_fields.items()
            }
            xyz_rmse_accum = []
            xyz_peak_accum = []
            for component in COMPONENTS:
                metric = metrics(hr_fields[component], up_fields[component])
                xyz_rmse_accum.append(metric["rmse"])
                xyz_peak_accum.append(metric["peak_ratio"])
                rows.append(
                    {
                        "case_name": sample.case_name,
                        "frame_number": sample.frame_number,
                        "component": component,
                        "scale": args.scale,
                        "method": method,
                        "row_offset": "" if row_offset is None else row_offset,
                        "col_offset": "" if col_offset is None else col_offset,
                        "hr_shape": f"{hr_fields[component].shape[0]}x{hr_fields[component].shape[1]}",
                        "lr_shape": f"{lr_fields[component].shape[0]}x{lr_fields[component].shape[1]}",
                        **metric,
                    }
                )
            if method.startswith("point_"):
                score = float(np.mean(xyz_rmse_accum))
                if score < best_score:
                    best_score = score
                    best_point_name = method
                    best_plot_payload = (lr_fields, up_fields)

        if plotted < args.plot_samples and best_plot_payload is not None:
            lr_fields, up_fields = best_plot_payload
            figure_name = f"{sample.output_stem}_xyz_{best_point_name}_scale{args.scale}.png"
            plot_xyz_sample(
                args.output_dir / "figures" / figure_name,
                f"{sample.case_name} frame {sample.frame_number:06d}, 4x direct point ({best_point_name})",
                hr_fields,
                up_fields,
                lr_fields,
                args.value_percentile,
                args.error_percentile,
            )
            plotted += 1

    write_csv(args.output_dir / "metrics_per_sample_component.csv", rows)
    write_csv(args.output_dir / "summary_by_method_component.csv", summarize(rows, ("method", "component")))
    write_csv(args.output_dir / "summary_by_method.csv", summarize(rows, ("method",)))
    print(f"source_root: {source_root}")
    print(f"samples_per_split: {discovery['samples_per_split']}")
    print(f"evaluated_samples: {len(samples)}")
    print(f"wrote: {args.output_dir}")


if __name__ == "__main__":
    main()
