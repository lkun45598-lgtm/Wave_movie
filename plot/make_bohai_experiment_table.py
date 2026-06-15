#!/usr/bin/env python3
"""Build a paper-style experiment registry CSV for Bohai sparse reconstruction.

The input is the metrics_summary.csv produced by bohai_multimodel_compare.py.
The output follows the wide benchmark-table style used in the user's example:
one method per row, test metrics followed by training/evaluation settings.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


DEFAULT_METRICS = Path("plot/bohai_multimodel_compare_expanded_outputs/metrics_summary.csv")
DEFAULT_OUTPUT = Path("plot/bohai_experiment_tables/bohai_xyz_sparsemask2x_experiment_table.csv")

FIELDS = [
    "Dataset",
    "SuperResolution",
    "Method/Metric",
    "Model",
    "test_MAE",
    "test_MSE",
    "test_PSNR",
    "test_RMSE",
    "test_SSIM",
    "test_rel2",
    "test_HIMSE",
    "test_CSI",
    "test_count",
    "test_hi_count",
    "test_tp",
    "test_fp",
    "test_fn",
    "crucial setting",
    "GPU_nums",
    "batch_size",
    "lr",
    "random_seed",
    "optimizer",
    "scheduler",
    "epochs",
    "loss_fn",
    "output_size",
    "input_size",
    "train/val/test_split",
    "normalization",
    "best_epoch",
    "early_stop_epoch",
    "Note",
]

METHOD_ORDER = [
    "Linear Interp.",
    "FNO",
    "M2NO2d",
    "MWT2d",
    "Galerkin Transformer",
    "SwinIR",
    "Swin Transformer",
    "EDSR",
    "UNet2D",
    "Temporal3DUNet",
    "ResShift",
]

BASE_SETTINGS = {
    "Dataset": "Bohai-XYZ",
    "SuperResolution": "SparseMask x2 same-grid, 25% observed, [200,150] sparse --> [200,150] full",
    "GPU_nums": "RTX 4090*1",
    "random_seed": "42",
    "optimizer": "AdamW",
    "scheduler": "StepLR",
    "epochs": "200",
    "loss_fn": "active_missing composite L1 (l1+gradient+magnitude+observed+peak)",
    "output_size": "[200,150]",
    "input_size": "5 temporal frames x 7 channels, [200,150] (35ch)",
    "train/val/test_split": "0.8/0.1/0.1",
    "normalization": "none",
    "best_epoch": "",
    "early_stop_epoch": "",
}

MODEL_SETTINGS = {
    "Linear Interp.": {
        "Method/Metric": "Interpolation",
        "crucial setting": "25% regular sparse observations + linear interpolation anchor",
        "GPU_nums": "",
        "batch_size": "",
        "lr": "",
        "random_seed": "",
        "optimizer": "",
        "scheduler": "",
        "epochs": "",
        "loss_fn": "N/A",
    },
    "FNO": {
        "Method/Metric": "Neural Operator",
        "crucial setting": "FNO2d, modes=24, same-grid sparse reconstruction",
        "batch_size": "16",
        "lr": "0.0001",
    },
    "M2NO2d": {
        "Method/Metric": "Neural Operator",
        "crucial setting": "M2NO2d baseline, same-grid sparse reconstruction",
        "batch_size": "16",
        "lr": "0.0001",
    },
    "MWT2d": {
        "Method/Metric": "Neural Operator",
        "crucial setting": "MWT2d baseline, same-grid sparse reconstruction",
        "batch_size": "8",
        "lr": "0.0001",
    },
    "Galerkin Transformer": {
        "Method/Metric": "Transformer",
        "crucial setting": "Galerkin Transformer baseline",
        "batch_size": "8",
        "lr": "0.0001",
    },
    "SwinIR": {
        "Method/Metric": "Transformer",
        "crucial setting": "SwinIR restoration baseline",
        "batch_size": "24",
        "lr": "0.0001",
    },
    "Swin Transformer": {
        "Method/Metric": "Transformer",
        "crucial setting": "plain Swin Transformer baseline",
        "batch_size": "16",
        "lr": "0.0001",
    },
    "EDSR": {
        "Method/Metric": "CNN based",
        "crucial setting": "EDSR restoration, no geometric upsampling",
        "batch_size": "64",
        "lr": "0.0001",
    },
    "UNet2D": {
        "Method/Metric": "CNN based",
        "crucial setting": "2D U-Net same-grid restoration",
        "batch_size": "64",
        "lr": "0.0001",
    },
    "Temporal3DUNet": {
        "Method/Metric": "CNN based",
        "crucial setting": "5-frame Temporal 3D U-Net",
        "batch_size": "48",
        "lr": "0.0001",
    },
    "ResShift": {
        "Method/Metric": "Diffusion",
        "crucial setting": "15-step residual shifting diffusion, sparse-known constraint, MSE auxiliary loss",
        "batch_size": "32",
        "lr": "0.00005",
        "loss_fn": "active_missing composite L1 + ResShift MSE auxiliary loss",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--component", default="XYZ")
    parser.add_argument("--scope", default="all")
    return parser.parse_args()


def read_metrics(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {
            (row["component"], row["source"], row["scope"]): row
            for row in reader
        }


def format_number(value: str | float, digits: int = 8) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}g}"


def format_integer(value: str | float) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return str(int(round(number)))


def build_rows(metrics: dict[tuple[str, str, str], dict[str, str]], component: str, scope: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    available = {source for comp, source, scp in metrics if comp == component and scp == scope}
    ordered_sources = [source for source in METHOD_ORDER if source in available]
    ordered_sources.extend(sorted(source for source in available if source not in ordered_sources))

    for source in ordered_sources:
        metric = metrics[(component, source, scope)]
        settings = {**BASE_SETTINGS, **MODEL_SETTINGS.get(source, {})}
        rmse = float(metric["rmse"])
        mse = rmse * rmse
        note = (
            f"Metrics from metrics_summary.csv component={component}, scope={scope}; "
            "test_rel2 is relative L2 norm; best_epoch not recorded in logs."
        )
        row = {
            **{field: "" for field in FIELDS},
            **settings,
            "Model": source,
            "test_MAE": format_number(metric.get("mae", "")),
            "test_MSE": format_number(mse),
            "test_PSNR": format_number(metric.get("psnr", "")),
            "test_RMSE": format_number(metric.get("rmse", "")),
            "test_SSIM": format_number(metric.get("ssim", "")),
            "test_rel2": format_number(metric.get("rel2", "")),
            "test_HIMSE": format_number(metric.get("himse", "")),
            "test_CSI": format_number(metric.get("csi", "")),
            "test_count": format_integer(metric.get("count", "")),
            "test_hi_count": format_integer(metric.get("hi_count", "")),
            "test_tp": format_integer(metric.get("tp", "")),
            "test_fp": format_integer(metric.get("fp", "")),
            "test_fn": format_integer(metric.get("fn", "")),
            "Note": note,
        }
        rows.append({field: str(row.get(field, "")) for field in FIELDS})
    return rows


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    metrics = read_metrics(args.metrics)
    rows = build_rows(metrics, args.component, args.scope)
    if not rows:
        raise SystemExit(f"No rows found for component={args.component}, scope={args.scope} in {args.metrics}")
    write_csv(rows, args.output)
    print(f"[saved] {args.output}")
    print(f"[rows] {len(rows)}")


if __name__ == "__main__":
    main()
