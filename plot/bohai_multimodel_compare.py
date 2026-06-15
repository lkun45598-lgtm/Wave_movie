#!/usr/bin/env python3
"""Bohai XYZ sparse reconstruction multi-model plots and metrics.

This script compares the current full-test prediction folders for
ResShift and available deterministic baselines.

Outputs:
- PPT-ready field comparison figures.
- PPT-ready absolute-error figures.
- Paper-style block figures with zoomed LR anchor + model rows.
- Error-energy spectrum figures.
- Full-test metrics CSV/Markdown tables.

Metric conventions:
- HIMSE: high-intensity MSE where the HR event strength is above threshold.
- CSI: Critical Success Index after thresholding event strength at threshold.
- SSIM: full-frame only; masked SSIM is left as NaN because it is not standard.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_wave_movie")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.transforms import blended_transform_factory
from skimage.metrics import structural_similarity


DATA_ROOT = Path("/data/Bohai_Sea/process_data_sparsemask_2x")
OUT_ROOT = Path("/data1/user/lz/wave_movie/plot/bohai_multimodel_compare_outputs")
TESTOUT_ROOT = Path("/data1/user/lz/wave_movie/testouts")
BASELINE_ROOT = TESTOUT_ROOT / "baselines_xyz_sparsemask2x"

COMPONENTS = ("Vx", "Vy", "Vz")
PLOT_COMPONENTS = ("Vx", "Vy", "Vz", "magnitude")
METRIC_COMPONENTS = ("XYZ", "Vx", "Vy", "Vz", "magnitude")
SCOPES = ("all", "observed", "missing", "active_missing")
EPS = 1e-12


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    label: str
    prediction_dir: Path
    color: str
    linestyle: str = "-"
    linewidth: float = 2.0


MODEL_SPECS: dict[str, ModelSpec] = {
    "resshift": ModelSpec(
        "resshift",
        "ResShift",
        TESTOUT_ROOT / "Resshift_SparseMask2xObserved_XYZ_MSEAux_BS32_200ep" / "predictions",
        "#7b2d8b",
        linewidth=2.6,
    ),
    "edsr": ModelSpec(
        "edsr",
        "EDSR",
        BASELINE_ROOT / "edsr_restoration_gpu1" / "predictions",
        "#f58518",
    ),
    "unet": ModelSpec(
        "unet",
        "UNet2D",
        BASELINE_ROOT / "unet2d_gpu0" / "predictions",
        "#4c78a8",
    ),
    "temporal3dunet": ModelSpec(
        "temporal3dunet",
        "Temporal3DUNet",
        BASELINE_ROOT / "temporal3dunet_gpu2" / "predictions",
        "#4c78a8",
        linewidth=2.2,
    ),
    "fno": ModelSpec(
        "fno",
        "FNO",
        BASELINE_ROOT / "fno2d_modes24_gpu0" / "predictions",
        "#72b7b2",
    ),
    "m2no2d": ModelSpec(
        "m2no2d",
        "M2NO2d",
        BASELINE_ROOT / "m2no2d_gpu1" / "predictions",
        "#b279a2",
    ),
    "unet2d": ModelSpec(
        "unet2d",
        "UNet2D",
        BASELINE_ROOT / "unet2d_gpu0" / "predictions",
        "#4c78a8",
    ),
    "swinir": ModelSpec(
        "swinir",
        "SwinIR",
        BASELINE_ROOT / "swinir_restoration_gpu0" / "predictions",
        "#e45756",
    ),
    "swin_transformer": ModelSpec(
        "swin_transformer",
        "Swin Transformer",
        BASELINE_ROOT / "swin_transformer_gpu3" / "predictions",
        "#ff9da6",
    ),
    "galerkin_transformer": ModelSpec(
        "galerkin_transformer",
        "Galerkin Transformer",
        BASELINE_ROOT / "galerkin_transformer_gpu4" / "predictions",
        "#54a24b",
    ),
    "mwt2d": ModelSpec(
        "mwt2d",
        "MWT2d",
        BASELINE_ROOT / "mwt2d_gpu2" / "predictions",
        "#9d755d",
    ),
}

SOURCE_COLORS = {
    "Linear Interp.": "#202020",
    "ResShift": MODEL_SPECS["resshift"].color,
    "EDSR": MODEL_SPECS["edsr"].color,
    "UNet2D": MODEL_SPECS["unet"].color,
    "Temporal3DUNet": MODEL_SPECS["temporal3dunet"].color,
    "FNO": MODEL_SPECS["fno"].color,
    "M2NO2d": MODEL_SPECS["m2no2d"].color,
    "SwinIR": MODEL_SPECS["swinir"].color,
    "Swin Transformer": MODEL_SPECS["swin_transformer"].color,
    "Galerkin Transformer": MODEL_SPECS["galerkin_transformer"].color,
    "MWT2d": MODEL_SPECS["mwt2d"].color,
}

DISPLAY_ORDER = [
    "Linear Interp.",
    "UNet2D",
    "EDSR",
    "SwinIR",
    "Swin Transformer",
    "Temporal3DUNet",
    "FNO",
    "M2NO2d",
    "MWT2d",
    "Galerkin Transformer",
    "ResShift",
]

SPECTRUM_DISPLAY_ORDER = [
    "FNO",
    "EDSR",
    "UNet2D",
    "Swin Transformer",
    "ResShift",
]

SPECTRUM_LEGEND_LABELS = {
    "UNet2D": "UNet",
    "Swin Transformer": "SwinT",
    "ResShift": "ResShift-15",
}

MODEL_TITLE_OVERRIDES = {
    "Temporal3DUNet": "3D U-Net",
    "Galerkin Transformer": "Galerkin\nTransformer",
    "Swin Transformer": "Swin\nTransformer",
}


@dataclass
class FrameMetrics:
    mae: float
    rmse: float
    psnr: float
    ssim: float
    rel2: float
    himse: float
    csi: float
    count: int
    hi_count: int
    tp: int
    fp: int
    fn: int


@dataclass
class MetricAccumulator:
    sum_abs: float = 0.0
    sum_sq: float = 0.0
    sum_target_sq: float = 0.0
    count: int = 0
    target_min: float = float("inf")
    target_max: float = float("-inf")
    hi_sum_sq: float = 0.0
    hi_count: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    ssim_values: list[float] = field(default_factory=list)

    def update(self, pred_values: np.ndarray, target_values: np.ndarray, metrics: FrameMetrics) -> None:
        pred_flat = np.asarray(pred_values, dtype=np.float64).reshape(-1)
        target_flat = np.asarray(target_values, dtype=np.float64).reshape(-1)
        if pred_flat.size == 0:
            return
        diff = pred_flat - target_flat
        self.sum_abs += float(np.sum(np.abs(diff)))
        self.sum_sq += float(np.dot(diff, diff))
        self.sum_target_sq += float(np.dot(target_flat, target_flat))
        self.count += int(diff.size)
        self.target_min = min(self.target_min, float(np.min(target_flat)))
        self.target_max = max(self.target_max, float(np.max(target_flat)))
        self.hi_sum_sq += float(metrics.himse * metrics.hi_count) if math.isfinite(metrics.himse) else 0.0
        self.hi_count += int(metrics.hi_count)
        self.tp += int(metrics.tp)
        self.fp += int(metrics.fp)
        self.fn += int(metrics.fn)
        if math.isfinite(metrics.ssim):
            self.ssim_values.append(float(metrics.ssim))

    def to_row(self) -> dict[str, float | int]:
        if self.count == 0:
            return {
                "mae": float("nan"),
                "rmse": float("nan"),
                "psnr": float("nan"),
                "ssim": float("nan"),
                "rel2": float("nan"),
                "himse": float("nan"),
                "csi": float("nan"),
                "count": 0,
                "hi_count": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
            }
        rmse = math.sqrt(self.sum_sq / self.count)
        data_range = self.target_max - self.target_min
        denom = self.tp + self.fp + self.fn
        rel2 = math.sqrt(self.sum_sq / self.sum_target_sq) if self.sum_target_sq > 0 else float("nan")
        return {
            "mae": self.sum_abs / self.count,
            "rmse": rmse,
            "psnr": psnr_from_rmse(rmse, data_range),
            "ssim": float(np.mean(self.ssim_values)) if self.ssim_values else float("nan"),
            "rel2": rel2,
            "himse": self.hi_sum_sq / self.hi_count if self.hi_count > 0 else float("nan"),
            "csi": self.tp / denom if denom > 0 else float("nan"),
            "count": self.count,
            "hi_count": self.hi_count,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--models", default="resshift,edsr,temporal3dunet,fno,m2no2d")
    parser.add_argument("--frame", default="S1_TTTZ_000050")
    parser.add_argument("--components", default="Vx,Vy,Vz,magnitude")
    parser.add_argument("--metric-components", default="XYZ,Vx,Vy,Vz,magnitude")
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--zoom-size", type=int, default=72)
    parser.add_argument("--dpi", type=int, default=260)
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--skip-spectrum", action="store_true")
    parser.add_argument("--skip-paper-blocks", action="store_true")
    return parser.parse_args()


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("_")


def base_from_prediction(path: Path) -> str:
    if not path.name.endswith("_sr.npy"):
        raise ValueError(f"Prediction must be named *_sr.npy: {path}")
    return path.name[: -len("_sr.npy")]


def parse_case_frame(base_name: str) -> tuple[str, int]:
    case, sep, frame_text = base_name.rpartition("_")
    if not sep or not frame_text.isdigit():
        raise ValueError(f"Cannot parse case/frame from {base_name}")
    return case, int(frame_text)


def sort_key(base_name: str) -> tuple[str, int, str]:
    case, frame = parse_case_frame(base_name)
    return case, frame, base_name


def resolve_bases(dataset_root: Path, max_frames: int | None) -> list[str]:
    hr_dir = dataset_root / "test" / "hr" / "Vz"
    bases = sorted((path.stem for path in hr_dir.glob("*.npy")), key=sort_key)
    if max_frames is not None:
        bases = bases[:max_frames]
    if not bases:
        raise FileNotFoundError(f"No HR frames found under {hr_dir}")
    return bases


def resolve_models(model_slugs: list[str]) -> list[ModelSpec]:
    unknown = [slug for slug in model_slugs if slug not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"Unknown model slug(s): {unknown}. Available: {sorted(MODEL_SPECS)}")
    models = [MODEL_SPECS[slug] for slug in model_slugs]
    for model in models:
        if not model.prediction_dir.exists():
            raise FileNotFoundError(f"Missing prediction directory for {model.label}: {model.prediction_dir}")
    return models


def prediction_maps(models: list[ModelSpec]) -> dict[str, dict[str, Path]]:
    maps: dict[str, dict[str, Path]] = {}
    for model in models:
        model_map = {
            base_from_prediction(path): path
            for path in sorted(model.prediction_dir.glob("*_sr.npy"), key=lambda p: sort_key(base_from_prediction(p)))
        }
        if not model_map:
            raise FileNotFoundError(f"No *_sr.npy files found for {model.label}: {model.prediction_dir}")
        maps[model.label] = model_map
    return maps


def load_field(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.asarray(np.load(path), dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[-1] == 1:
        arr = arr[0, ..., 0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D field, got {arr.shape}: {path}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values found in {path}")
    return arr.astype(np.float32, copy=False)


def load_stack(dataset_root: Path, split: str, variables: tuple[str, ...], base: str) -> np.ndarray:
    root = dataset_root / "test" / split
    return np.stack([load_field(root / variable / f"{base}.npy") for variable in variables], axis=-1)


def load_mask(dataset_root: Path, base: str) -> np.ndarray:
    return load_field(dataset_root / "test" / "lr" / "mask_observed" / f"{base}.npy") > 0.5


def load_prediction(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected [H,W,3] prediction, got {arr.shape}: {path}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values found in {path}")
    return arr.astype(np.float32, copy=False)


def load_coordinate_extent(dataset_root: Path) -> tuple[list[float], str, str]:
    static_hr = dataset_root / "static_variables" / "hr"
    x_path = static_hr / "00_lon_rho.npy"
    y_path = static_hr / "10_lat_rho.npy"
    if x_path.exists() and y_path.exists():
        x = np.asarray(np.load(x_path), dtype=np.float64)
        y = np.asarray(np.load(y_path), dtype=np.float64)
        x = (x - np.nanmin(x)) / 1000.0
        y = (y - np.nanmin(y)) / 1000.0
        return [
            float(np.nanmin(x)),
            float(np.nanmax(x)),
            float(np.nanmin(y)),
            float(np.nanmax(y)),
        ], "X offset (km)", "Y offset (km)"
    return [0.0, 149.0, 0.0, 199.0], "X index", "Y index"


def component_array(xyz: np.ndarray, component: str) -> np.ndarray:
    if component == "XYZ":
        return xyz
    if component == "magnitude":
        return np.linalg.norm(xyz, axis=-1)
    if component not in COMPONENTS:
        raise ValueError(f"Unsupported component: {component}")
    return xyz[..., COMPONENTS.index(component)]


def event_strength(values: np.ndarray, component: str) -> np.ndarray:
    if component == "XYZ":
        return np.linalg.norm(values, axis=-1)
    return np.abs(values)


def values_for_mask(values: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return values
    if values.ndim == 2:
        return values[mask]
    if values.ndim == 3:
        return values[mask, :]
    raise ValueError(f"Unsupported rank for masked values: {values.shape}")


def psnr_from_rmse(rmse: float, data_range: float) -> float:
    if rmse <= EPS or data_range <= EPS:
        return float("nan")
    return 20.0 * math.log10(data_range / rmse)


def compute_ssim_full(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.shape != target.shape:
        raise ValueError(f"SSIM shape mismatch: {pred.shape} vs {target.shape}")
    if pred.ndim == 2:
        data_range = float(np.max(target) - np.min(target))
        if data_range <= EPS:
            return float("nan")
        return float(structural_similarity(target, pred, data_range=data_range))
    if pred.ndim == 3 and pred.shape[-1] == 3:
        values = []
        for idx in range(3):
            data_range = float(np.max(target[..., idx]) - np.min(target[..., idx]))
            if data_range > EPS:
                values.append(float(structural_similarity(target[..., idx], pred[..., idx], data_range=data_range)))
        return float(np.mean(values)) if values else float("nan")
    return float("nan")


def compute_frame_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    scope_mask: np.ndarray | None,
    high_mask: np.ndarray,
    pred_event: np.ndarray,
    target_event: np.ndarray,
    *,
    compute_ssim: bool,
) -> tuple[FrameMetrics, np.ndarray, np.ndarray]:
    pred_values = np.asarray(values_for_mask(pred, scope_mask), dtype=np.float64)
    target_values = np.asarray(values_for_mask(target, scope_mask), dtype=np.float64)
    pred_flat = pred_values.reshape(-1)
    target_flat = target_values.reshape(-1)
    if pred_flat.size == 0:
        empty = np.asarray([], dtype=np.float64)
        return (
            FrameMetrics(
                mae=float("nan"),
                rmse=float("nan"),
                psnr=float("nan"),
                ssim=float("nan"),
                rel2=float("nan"),
                himse=float("nan"),
                csi=float("nan"),
                count=0,
                hi_count=0,
                tp=0,
                fp=0,
                fn=0,
            ),
            empty,
            empty,
        )

    diff = pred_flat - target_flat
    rmse = math.sqrt(float(np.dot(diff, diff)) / pred_flat.size)
    data_range = float(np.max(target_flat) - np.min(target_flat))
    target_norm_sq = float(np.dot(target_flat, target_flat))
    rel2 = math.sqrt(float(np.dot(diff, diff)) / target_norm_sq) if target_norm_sq > 0 else float("nan")

    scope_bool = np.ones_like(high_mask, dtype=bool) if scope_mask is None else scope_mask
    hi_scope = scope_bool & high_mask
    hi_pred = np.asarray(values_for_mask(pred, hi_scope), dtype=np.float64).reshape(-1)
    hi_target = np.asarray(values_for_mask(target, hi_scope), dtype=np.float64).reshape(-1)
    if hi_pred.size:
        hi_diff = hi_pred - hi_target
        himse = float(np.dot(hi_diff, hi_diff) / hi_diff.size)
    else:
        himse = float("nan")

    pred_pos = pred_event[scope_bool]
    target_pos = target_event[scope_bool]
    tp = int(np.count_nonzero(pred_pos & target_pos))
    fp = int(np.count_nonzero(pred_pos & ~target_pos))
    fn = int(np.count_nonzero(~pred_pos & target_pos))
    denom = tp + fp + fn
    csi = tp / denom if denom > 0 else float("nan")

    ssim_value = compute_ssim_full(pred, target) if compute_ssim and scope_mask is None else float("nan")
    return (
        FrameMetrics(
            mae=float(np.mean(np.abs(diff))),
            rmse=rmse,
            psnr=psnr_from_rmse(rmse, data_range),
            ssim=ssim_value,
            rel2=rel2,
            himse=himse,
            csi=csi,
            count=int(pred_flat.size),
            hi_count=int(hi_pred.size),
            tp=tp,
            fp=fp,
            fn=fn,
        ),
        pred_values,
        target_values,
    )


def format_float(value: float | int | str, digits: int = 6) -> str:
    if isinstance(value, str):
        return value
    try:
        f = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(f):
        return ""
    if abs(f) >= 1000 or (0 < abs(f) < 1e-4):
        return f"{f:.{digits}e}"
    return f"{f:.{digits}f}"


def write_csv(rows: list[dict[str, object]], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def evaluate_models(
    dataset_root: Path,
    models: list[ModelSpec],
    model_maps: dict[str, dict[str, Path]],
    bases: list[str],
    metric_components: list[str],
    active_threshold: float,
    out_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summary_acc: dict[tuple[str, str, str], MetricAccumulator] = {}
    per_frame_rows: list[dict[str, object]] = []
    source_labels = ["Linear Interp.", *[model.label for model in models]]

    for frame_index, base in enumerate(bases, start=1):
        hr = load_stack(dataset_root, "hr", COMPONENTS, base)
        interp = load_stack(dataset_root, "lr", tuple(f"{name}_interp" for name in COMPONENTS), base)
        mask_observed = load_mask(dataset_root, base)
        mask_missing = ~mask_observed

        source_xyz: dict[str, np.ndarray] = {"Linear Interp.": interp}
        for model in models:
            pred_path = model_maps[model.label].get(base)
            if pred_path is None:
                raise FileNotFoundError(f"Missing {model.label} prediction for {base}")
            source_xyz[model.label] = load_prediction(pred_path)

        for component in metric_components:
            target = component_array(hr, component)
            target_strength = event_strength(target, component)
            high_mask = target_strength > active_threshold
            scope_masks: dict[str, np.ndarray | None] = {
                "all": None,
                "observed": mask_observed,
                "missing": mask_missing,
                "active_missing": mask_missing & high_mask,
            }
            target_event = target_strength > active_threshold

            for source in source_labels:
                pred = component_array(source_xyz[source], component)
                pred_event = event_strength(pred, component) > active_threshold
                for scope, scope_mask in scope_masks.items():
                    metrics, pred_values, target_values = compute_frame_metrics(
                        pred,
                        target,
                        scope_mask,
                        high_mask,
                        pred_event,
                        target_event,
                        compute_ssim=(scope == "all"),
                    )
                    row = {
                        "frame": base,
                        "component": component,
                        "source": source,
                        "scope": scope,
                        "mae": metrics.mae,
                        "rmse": metrics.rmse,
                        "psnr": metrics.psnr,
                        "ssim": metrics.ssim,
                        "rel2": metrics.rel2,
                        "himse": metrics.himse,
                        "csi": metrics.csi,
                        "count": metrics.count,
                        "hi_count": metrics.hi_count,
                        "tp": metrics.tp,
                        "fp": metrics.fp,
                        "fn": metrics.fn,
                    }
                    per_frame_rows.append(row)
                    key = (component, source, scope)
                    summary_acc.setdefault(key, MetricAccumulator()).update(pred_values, target_values, metrics)

        if frame_index == 1 or frame_index % 100 == 0 or frame_index == len(bases):
            print(f"[metrics] {frame_index}/{len(bases)} {base}", flush=True)

    summary_rows: list[dict[str, object]] = []
    for (component, source, scope), acc in sorted(summary_acc.items()):
        metrics = acc.to_row()
        summary_rows.append(
            {
                "component": component,
                "source": source,
                "scope": scope,
                **metrics,
            }
        )

    fields = [
        "component",
        "source",
        "scope",
        "mae",
        "rmse",
        "psnr",
        "ssim",
        "rel2",
        "himse",
        "csi",
        "count",
        "hi_count",
        "tp",
        "fp",
        "fn",
    ]
    write_csv(summary_rows, out_dir / "metrics_summary.csv", fields)
    write_csv(per_frame_rows, out_dir / "metrics_per_frame.csv", ["frame", *fields])
    write_summary_markdown(summary_rows, out_dir / "metrics_summary.md", active_threshold)
    return summary_rows, per_frame_rows


def summary_lookup(rows: list[dict[str, object]]) -> dict[tuple[str, str, str], dict[str, object]]:
    return {(str(row["component"]), str(row["source"]), str(row["scope"])): row for row in rows}


def write_summary_markdown(rows: list[dict[str, object]], path: Path, active_threshold: float) -> None:
    lookup = summary_lookup(rows)
    components = [component for component in METRIC_COMPONENTS if any(str(row["component"]) == component for row in rows)]
    available_sources = {str(row["source"]) for row in rows}
    sources = [source for source in DISPLAY_ORDER if source in available_sources]
    sources.extend(sorted(source for source in available_sources if source not in sources))
    lines = [
        "# Bohai Multi-Model Metrics",
        "",
        f"- Active threshold: `{active_threshold}`.",
        "- HIMSE: MSE on high-intensity HR pixels within the selected scope.",
        "- CSI: `TP / (TP + FP + FN)` after thresholding event strength.",
        "- SSIM is full-frame only; masked-scope SSIM is intentionally left blank in the CSV.",
        "",
    ]
    for component in components:
        lines.extend(
            [
                f"## {component} Active-Missing Summary",
                "",
                "| Source | MAE | RMSE | PSNR | SSIM(full) | HIMSE | CSI |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for source in sources:
            active = lookup.get((component, source, "active_missing"))
            full = lookup.get((component, source, "all"))
            if active is None:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        source,
                        format_float(active["mae"]),
                        format_float(active["rmse"]),
                        format_float(active["psnr"]),
                        format_float(full["ssim"] if full is not None else float("nan")),
                        format_float(active["himse"]),
                        format_float(active["csi"]),
                    ]
                )
                + " |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def finite_abs_concat(arrays: list[np.ndarray]) -> np.ndarray:
    values = [np.abs(np.asarray(arr, dtype=np.float64)).ravel() for arr in arrays]
    merged = np.concatenate(values)
    merged = merged[np.isfinite(merged)]
    return merged if merged.size else np.asarray([1.0], dtype=np.float64)


def robust_sym_limit(arrays: list[np.ndarray], percentile: float = 99.5) -> float:
    return max(float(np.percentile(finite_abs_concat(arrays), percentile)), 1e-6)


def robust_pos_limit(arrays: list[np.ndarray], percentile: float = 99.0) -> float:
    return max(float(np.percentile(finite_abs_concat(arrays), percentile)), 1e-6)


def style_map_axis(ax: plt.Axes, xlabel: str, ylabel: str, show_ylabel: bool) -> None:
    ax.set_xlabel(xlabel, fontsize=7.2, labelpad=1)
    ax.tick_params(axis="both", labelsize=6.8, length=2.0, pad=1.5)
    if show_ylabel:
        ax.set_ylabel(ylabel, fontsize=7.2, labelpad=2)
    else:
        ax.set_yticklabels([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)


def style_colorbar(cbar: matplotlib.colorbar.Colorbar, title: str) -> None:
    cbar.ax.set_title(title, fontsize=7.5, pad=5)
    cbar.ax.tick_params(labelsize=6.8, length=2.0)


def choose_zoom_box(reference: np.ndarray, box_size: int) -> tuple[slice, slice]:
    if box_size < 8:
        raise ValueError("--zoom-size must be >= 8")
    height, width = reference.shape
    size = min(box_size, height, width)
    score = np.abs(reference)
    peak_y, peak_x = np.unravel_index(int(np.argmax(score)), score.shape)
    half = size // 2
    y0 = max(0, min(height - size, peak_y - half))
    x0 = max(0, min(width - size, peak_x - half))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def normalize_nonnegative_map(values: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(np.abs(arr), copy=False)
    scale = float(np.percentile(arr, percentile))
    if scale <= EPS:
        return arr
    return arr / scale


def box_sum_map(values: np.ndarray, box_size: int) -> np.ndarray:
    """Compute summed scores for every box_size x box_size window."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D score map, got {arr.shape}")
    h, w = arr.shape
    size = min(box_size, h, w)
    if size < 8:
        raise ValueError("--zoom-size must be >= 8")
    csum = np.pad(arr, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    window = (
        csum[size:, size:]
        - csum[:-size, size:]
        - csum[size:, :-size]
        + csum[:-size, :-size]
    )
    return window


def top_window_origins(score_map: np.ndarray, box_size: int, *, limit: int = 8) -> list[tuple[int, int]]:
    """Return several high-scoring window origins with simple non-max suppression."""
    summed = box_sum_map(score_map, box_size)
    if summed.size == 0:
        return []
    work = np.asarray(summed, dtype=np.float64).copy()
    origins: list[tuple[int, int]] = []
    suppress = max(1, int(box_size * 0.55))
    for _ in range(limit):
        if not np.isfinite(work).any():
            break
        flat_index = int(np.nanargmax(work))
        value = float(work.ravel()[flat_index])
        if not math.isfinite(value):
            break
        y0, x0 = np.unravel_index(flat_index, work.shape)
        origins.append((int(y0), int(x0)))
        y1 = max(0, y0 - suppress)
        y2 = min(work.shape[0], y0 + suppress + 1)
        x1 = max(0, x0 - suppress)
        x2 = min(work.shape[1], x0 + suppress + 1)
        work[y1:y2, x1:x2] = -np.inf
    return origins


def choose_zoom_box_from_score(score_map: np.ndarray, box_size: int) -> tuple[slice, slice]:
    summed = box_sum_map(score_map, box_size)
    if summed.size == 0:
        raise ValueError("Score map is too small for the requested zoom size")
    y0, x0 = np.unravel_index(int(np.argmax(summed)), summed.shape)
    size = min(box_size, score_map.shape[0], score_map.shape[1])
    return slice(y0, y0 + size), slice(x0, x0 + size)


def choose_paper_zoom_box(
    *,
    hr: np.ndarray,
    interp: np.ndarray,
    predictions: dict[str, np.ndarray],
    box_size: int,
) -> tuple[slice, slice]:
    """Choose a crop that is visually useful for paper-style comparison.

    The crop should contain real target structure and enough model failure signal.
    Pure max-error crops are often visually uninformative, while pure max-amplitude
    crops can hide method differences.
    """
    if box_size < 8:
        raise ValueError("--zoom-size must be >= 8")
    size = min(box_size, hr.shape[0], hr.shape[1])

    hr_clean = np.nan_to_num(np.asarray(hr, dtype=np.float64), copy=False)
    gy, gx = np.gradient(hr_clean)
    hr_strength = normalize_nonnegative_map(hr_clean, percentile=99.2)
    hr_edge = normalize_nonnegative_map(np.hypot(gy, gx), percentile=99.2)

    method_errors = [np.abs(interp - hr), *[np.abs(pred - hr) for pred in predictions.values()]]
    error_mean = np.mean(method_errors, axis=0)
    error_spread = np.std(method_errors, axis=0)
    pred_stack = np.stack([interp, *predictions.values()], axis=0)
    field_spread = np.std(pred_stack, axis=0)

    interp_error = normalize_nonnegative_map(interp - hr, percentile=99.2)
    error_mean_n = normalize_nonnegative_map(error_mean, percentile=99.2)
    error_spread_n = normalize_nonnegative_map(error_spread, percentile=99.2)
    field_spread_n = normalize_nonnegative_map(field_spread, percentile=99.2)

    structure_map = normalize_nonnegative_map(0.58 * hr_strength + 0.42 * hr_edge, percentile=99.2)
    difficulty_map = normalize_nonnegative_map(
        0.48 * error_mean_n + 0.22 * error_spread_n + 0.20 * interp_error + 0.10 * field_spread_n,
        percentile=99.2,
    )
    combined_map = normalize_nonnegative_map(
        0.42 * structure_map + 0.58 * difficulty_map + 0.25 * structure_map * difficulty_map,
        percentile=99.2,
    )

    candidate_origins: list[tuple[int, int]] = []
    for candidate_map in [
        combined_map,
        structure_map * difficulty_map,
        hr_edge * difficulty_map,
        error_mean_n * structure_map,
        error_spread_n * structure_map,
    ]:
        for origin in top_window_origins(candidate_map, size, limit=6):
            if origin not in candidate_origins:
                candidate_origins.append(origin)

    if not candidate_origins:
        return choose_zoom_box_from_score(combined_map, size)

    area = float(size * size)
    structure_w = box_sum_map(structure_map, size) / area
    difficulty_w = box_sum_map(difficulty_map, size) / area
    edge_w = box_sum_map(hr_edge, size) / area
    spread_w = box_sum_map(error_spread_n, size) / area
    combined_w = box_sum_map(combined_map, size) / area

    best_origin = candidate_origins[0]
    best_score = -float("inf")
    for y0, x0 in candidate_origins:
        score = (
            0.34 * float(combined_w[y0, x0])
            + 0.26 * float(structure_w[y0, x0])
            + 0.24 * float(difficulty_w[y0, x0])
            + 0.10 * float(edge_w[y0, x0])
            + 0.06 * float(spread_w[y0, x0])
        )
        if score > best_score:
            best_score = score
            best_origin = (y0, x0)

    y0, x0 = best_origin
    return slice(y0, y0 + size), slice(x0, x0 + size)


def paper_method_order(predictions: dict[str, np.ndarray]) -> list[str]:
    preferred = DISPLAY_ORDER[1:]
    ordered = [label for label in preferred if label in predictions]
    ordered.extend(label for label in predictions if label not in ordered)
    return ordered


def spectrum_method_order(predictions: dict[str, np.ndarray]) -> list[str]:
    ordered = [label for label in SPECTRUM_DISPLAY_ORDER if label in predictions]
    ordered.extend(label for label in predictions if label not in ordered)
    return ordered


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def spectrum_legend_label(label: str) -> str:
    return SPECTRUM_LEGEND_LABELS.get(label, label)


def latex_spectrum_style(label: str) -> str:
    presets = {
        "UNet2D": "mark=triangle*, mark size=1.45pt, very thick, color=purple!70!black",
        "EDSR": "mark=diamond, mark size=1.35pt, thick, color=green!70!black",
        "FNO": "mark=diamond, mark size=1.35pt, mark options={solid, fill=white}, thick, color=purple",
        "Swin Transformer": "mark=+, mark size=1.75pt, thick, color=blue!70!black",
        "ResShift": "mark=star, mark size=1.75pt, very thick, color=red",
    }
    return presets.get(label, "mark=none, thick, color=black")


def matplotlib_spectrum_style(label: str) -> dict[str, object]:
    presets: dict[str, dict[str, object]] = {
        "UNet2D": {
            "color": "#4b1d6b",
            "linestyle": "-",
            "linewidth": 2.0,
            "marker": "^",
            "markersize": 4.2,
        },
        "EDSR": {
            "color": "#2ca25f",
            "linestyle": "-",
            "linewidth": 1.8,
            "marker": "d",
            "markersize": 3.5,
            "markerfacecolor": "white",
        },
        "FNO": {
            "color": "#5a009d",
            "linestyle": "-",
            "linewidth": 1.7,
            "marker": "D",
            "markersize": 3.5,
            "markerfacecolor": "white",
        },
        "Swin Transformer": {
            "color": "#386cb0",
            "linestyle": "-",
            "linewidth": 1.9,
            "marker": "+",
            "markersize": 5.5,
        },
        "ResShift": {
            "color": "#e41a1c",
            "linestyle": "-",
            "linewidth": 2.35,
            "marker": "*",
            "markersize": 5.0,
        },
    }
    style = dict(presets.get(label, {"color": "#333333", "linestyle": "-", "linewidth": 1.8, "marker": None}))
    if style.get("marker") is not None:
        style.setdefault("markevery", 4)
        style.setdefault("markeredgewidth", 0.75)
        style.setdefault("markeredgecolor", style["color"])
    return style


def latex_spectrum_caption(component: str, frame: str) -> str:
    return (
        f"Bohai {latex_escape(component)} error spectrum (log scale on y), "
        f"frame {latex_escape(frame)}."
    )


def write_spectrum_latex(
    *,
    path: Path,
    frame: str,
    component: str,
    curves: list[tuple[str, np.ndarray, dict[str, object]]],
    lr_nyquist: float,
    mid_boundary: float,
    k_max: int,
) -> None:
    all_k = np.concatenate([k for _, k, _ in curves])
    all_e = np.concatenate([e for _, _, e in curves])
    positive_e = all_e[all_e > 0]
    ymin = float(positive_e.min() * 0.5) if positive_e.size else 1e-6
    ymax = float(all_e.max() * 1.5) if all_e.size else 1.0
    xticks = ",".join(str(value) for value in range(0, int(k_max) + 1, 10))

    lines: list[str] = []
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \begin{tikzpicture}")
    lines.append("")
    lines.append(r"    %========================")
    lines.append(r"    % Main axis")
    lines.append(r"    %========================")
    lines.append(r"    \begin{axis}[")
    lines.append(r"      name=main,")
    lines.append(r"      width=0.88\linewidth,")
    lines.append(r"      height=0.35\linewidth,")
    lines.append(r"      xmode=normal,")
    lines.append(r"      ymode=log,")
    lines.append(r"      xlabel={FREQUENCY},")
    lines.append(r"      ylabel={AVERAGE ERROR ENERGY},")
    lines.append(f"      xmin=0, xmax={k_max},")
    lines.append(f"      ymin={ymin:.6g}, ymax={ymax:.6g},")
    lines.append(f"      xtick={{{xticks}}},")
    lines.append(r"      grid=both,")
    lines.append(r"      grid style={line width=0.1pt, draw=gray!25},")
    lines.append(r"      major grid style={line width=0.2pt, draw=gray!35},")
    lines.append(r"      ticklabel style={font=\footnotesize},")
    lines.append(r"      label style={font=\small},")
    lines.append(r"      legend style={")
    lines.append(r"        at={(0.5,0.985)},")
    lines.append(r"        anchor=north,")
    lines.append(r"        draw=none,")
    lines.append(r"        fill=white,")
    lines.append(r"        fill opacity=0.90,")
    lines.append(r"        text opacity=1,")
    lines.append(r"        font=\scriptsize,")
    lines.append(r"        legend columns=5,")
    lines.append(r"      },")
    lines.append(r"      legend cell align=left,")
    lines.append(r"      mark repeat=4,")
    lines.append(r"      mark size=1.6pt,")
    lines.append(r"      set layers,")
    lines.append(r"    ]")
    lines.append("")

    for label, k_values, energy_values in curves:
        style = latex_spectrum_style(label)
        coords = "\n".join(f"        ({int(k)},{float(e):.8e})" for k, e in zip(k_values, energy_values))
        lines.append(f"      % ---- {label} ----")
        lines.append(f"      \\addplot+[{style}] coordinates {{")
        lines.append(coords)
        lines.append("      };")
        lines.append(f"      \\addlegendentry{{{latex_escape(spectrum_legend_label(label))}}}")
        lines.append("")

    for value, label in [
        (lr_nyquist, "Sparse-grid Nyquist"),
        (mid_boundary, "Transition band"),
    ]:
        lines.append(f"      % ---- {label}: k={value:g} ----")
        lines.append(rf"      \addplot[gray!70, dashed, thin] coordinates {{({value:.6g},{ymin:.6g}) ({value:.6g},{ymax:.6g})}};")

    lines.append(r"    \end{axis}")
    lines.append(r"  \end{tikzpicture}")
    lines.append(f"  \\caption{{{latex_spectrum_caption(component, frame)}}}")
    lines.append(f"  \\label{{fig:spectrum_{safe_name(component)}_{safe_name(frame)}}}")
    lines.append(r"\end{figure}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compact_model_title(label: str) -> str:
    return MODEL_TITLE_OVERRIDES.get(label, label)


def reconstruction_title(label: str) -> str:
    if label == "Temporal3DUNet":
        return "3D U-Net\n5-frame recon."
    return f"{compact_model_title(label)}\nreconstruction"


def style_block_axis(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def plot_paper_block(
    *,
    frame: str,
    component: str,
    hr: np.ndarray,
    interp: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_dir: Path,
    dpi: int,
    zoom_size: int,
) -> Path:
    """Reference-paper style qualitative block.

    Layout mirrors common SR qualitative figures:
    a large zoomed LR/interpolation anchor on the left, then model
    reconstructions on the top row and their absolute errors below.
    """
    methods = paper_method_order(predictions)
    y_slice, x_slice = choose_paper_zoom_box(
        hr=hr,
        interp=interp,
        predictions={label: predictions[label] for label in methods},
        box_size=zoom_size,
    )
    hr_z = hr[y_slice, x_slice]
    interp_z = interp[y_slice, x_slice]
    pred_z = {label: predictions[label][y_slice, x_slice] for label in methods}
    err_z = {label: np.abs(pred - hr_z) for label, pred in pred_z.items()}

    is_mag = component == "magnitude"
    field_cmap = "viridis" if is_mag else "seismic"
    err_cmap = "afmhot"
    if is_mag:
        field_vmin = 0.0
        field_vmax = robust_pos_limit([interp_z, hr_z, *pred_z.values()], percentile=99.5)
        comp_label = "|V|"
    else:
        field_lim = robust_sym_limit([interp_z, hr_z, *pred_z.values()], percentile=99.5)
        field_vmin, field_vmax = -field_lim, field_lim
        comp_label = component
    err_vmax = robust_pos_limit(list(err_z.values()), percentile=97.5)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    n_methods = len(methods)
    fig_width = 4.0 + 2.05 * n_methods
    fig = plt.figure(figsize=(fig_width, 5.1), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        n_methods + 2,
        width_ratios=[2.15, *([1.0] * n_methods), 0.045],
        height_ratios=[1.0, 1.0],
        left=0.028,
        right=0.988,
        top=0.885,
        bottom=0.055,
        wspace=0.055,
        hspace=0.06,
    )

    left_ax = fig.add_subplot(gs[:, 0])
    left_im = left_ax.imshow(
        interp_z,
        origin="lower",
        cmap=field_cmap,
        vmin=field_vmin,
        vmax=field_vmax,
        interpolation="nearest",
    )
    left_ax.set_title(
        f"Bohai {comp_label} - Zoomed LR Anchor",
        fontsize=9.8,
        fontweight="bold",
        fontstyle="italic",
        pad=5,
    )
    inset_ax = left_ax.inset_axes([0.64, 0.62, 0.32, 0.32])
    inset_ax.imshow(
        hr,
        origin="lower",
        cmap=field_cmap,
        vmin=field_vmin,
        vmax=field_vmax,
        interpolation="nearest",
    )
    inset_ax.add_patch(
        plt.Rectangle(
            (x_slice.start, y_slice.start),
            x_slice.stop - x_slice.start,
            y_slice.stop - y_slice.start,
            fill=False,
            edgecolor="#ff3b30",
            linewidth=1.1,
            linestyle="--",
        )
    )
    inset_ax.set_xticks([])
    inset_ax.set_yticks([])
    inset_ax.set_xlim(0, hr.shape[1])
    inset_ax.set_ylim(0, hr.shape[0])
    for spine in inset_ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_edgecolor("#666666")
    style_block_axis(left_ax)

    field_im = left_im
    err_im = None
    for col, label in enumerate(methods, start=1):
        field_ax = fig.add_subplot(gs[0, col])
        field_im = field_ax.imshow(
            pred_z[label],
            origin="lower",
            cmap=field_cmap,
            vmin=field_vmin,
            vmax=field_vmax,
            interpolation="nearest",
        )
        title = compact_model_title(label)
        field_ax.set_title(
            title,
            fontsize=9.8,
            fontweight="bold",
            fontstyle="italic",
            color="#a52a2a" if label == "ResShift" else "black",
            pad=5,
        )
        style_block_axis(field_ax)

        err_ax = fig.add_subplot(gs[1, col])
        err_im = err_ax.imshow(
            err_z[label],
            origin="lower",
            cmap=err_cmap,
            vmin=0.0,
            vmax=err_vmax,
            interpolation="nearest",
        )
        style_block_axis(err_ax)

    field_cbar = fig.colorbar(field_im, cax=fig.add_subplot(gs[0, -1]))
    field_cbar.ax.tick_params(labelsize=6.4, length=2)
    if err_im is not None:
        err_cbar = fig.colorbar(err_im, cax=fig.add_subplot(gs[1, -1]))
        err_cbar.ax.tick_params(labelsize=6.4, length=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"paper_block_{safe_name(component)}_{frame}.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


def plot_field_row(
    *,
    frame: str,
    component: str,
    hr: np.ndarray,
    sparse: np.ndarray,
    interp: np.ndarray,
    predictions: dict[str, np.ndarray],
    extent: list[float],
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    dpi: int,
) -> Path:
    fields: list[tuple[str, np.ndarray]] = [
        ("Sparse Obs.\n25% regular grid", sparse),
        ("Linear Interp.\nanchor field", interp),
    ]
    fields.extend((reconstruction_title(label), predictions[label]) for label in paper_method_order(predictions))
    fields.append(("HR Reference\nfull field", hr))
    is_mag = component == "magnitude"
    cmap = "Reds" if is_mag else "seismic"
    if is_mag:
        vmin, vmax = 0.0, robust_pos_limit([arr for _, arr in fields], percentile=99.5)
        cbar_title = "|V|\nvalue"
    else:
        limit = robust_sym_limit([arr for _, arr in fields], percentile=99.5)
        vmin, vmax = -limit, limit
        cbar_title = f"{component}\nvalue"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    n_fields = len(fields)
    cbar_after = min(4, max(1, n_fields - 2))
    width_ratios = [1.0] * n_fields
    width_ratios.insert(cbar_after, 0.035)
    fig_width = max(14.0, 2.55 * n_fields)
    fig = plt.figure(figsize=(fig_width, 4.0), constrained_layout=False)
    gs = fig.add_gridspec(
        1,
        n_fields + 1,
        width_ratios=width_ratios,
        left=0.025,
        right=0.992,
        top=0.82,
        bottom=0.16,
        wspace=0.045,
    )
    panel_cols = [idx if idx < cbar_after else idx + 1 for idx in range(n_fields)]
    im = None
    for idx, ((title, data), col) in enumerate(zip(fields, panel_cols)):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(
            data,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=9.0, pad=4)
        style_map_axis(ax, xlabel, ylabel, show_ylabel=(idx == 0))
    if im is not None:
        cax = fig.add_subplot(gs[0, cbar_after])
        cbar = fig.colorbar(im, cax=cax)
        style_colorbar(cbar, cbar_title)
    fig.suptitle(f"Bohai {component} field comparison - {frame}", fontsize=11.0, y=0.965)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fields_{safe_name(component)}_{frame}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def plot_error_row(
    *,
    frame: str,
    component: str,
    hr: np.ndarray,
    interp: np.ndarray,
    predictions: dict[str, np.ndarray],
    extent: list[float],
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    dpi: int,
) -> Path:
    errors: list[tuple[str, np.ndarray]] = [
        ("|Linear Interp. - HR|", np.abs(interp - hr)),
    ]
    errors.extend((f"|{compact_model_title(label).replace(chr(10), ' ')} - HR|", np.abs(predictions[label] - hr)) for label in paper_method_order(predictions))
    vmax = robust_pos_limit([arr for _, arr in errors], percentile=97.5)

    n_errors = len(errors)
    fig_width = max(12.0, 2.65 * n_errors)
    fig = plt.figure(figsize=(fig_width, 4.0), constrained_layout=False)
    gs = fig.add_gridspec(
        1,
        n_errors + 1,
        width_ratios=[*([1.0] * n_errors), 0.035],
        left=0.03,
        right=0.988,
        top=0.82,
        bottom=0.16,
        wspace=0.045,
    )
    im = None
    for idx, (title, data) in enumerate(errors):
        ax = fig.add_subplot(gs[0, idx])
        im = ax.imshow(
            data,
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=9.0, pad=4)
        style_map_axis(ax, xlabel, ylabel, show_ylabel=(idx == 0))
    if im is not None:
        cax = fig.add_subplot(gs[0, n_errors])
        cbar = fig.colorbar(im, cax=cax)
        style_colorbar(cbar, "abs.\nerror")
    fig.suptitle(f"Bohai {component} absolute error maps - {frame}", fontsize=11.0, y=0.965)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"errors_{safe_name(component)}_{frame}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def radial_error_spectrum(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    remove_mean: bool = True,
    smooth: int = 3,
    k_max: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    err = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    if remove_mean:
        err = err - float(np.nanmean(err))
    err = np.nan_to_num(err, copy=False)
    h, w = err.shape
    fft = np.fft.fft2(err) / math.sqrt(h * w)
    energy = np.abs(fft) ** 2
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    radius = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    bins = np.floor(radius + 0.5).astype(np.int64)
    if k_max is None:
        k_max = min(h, w) // 2
    valid = bins <= k_max
    sums = np.bincount(bins[valid].ravel(), weights=energy[valid].ravel(), minlength=k_max + 1)
    counts = np.bincount(bins[valid].ravel(), minlength=k_max + 1)
    spectrum = sums / np.maximum(counts, 1)
    if smooth > 1:
        kernel = np.ones(smooth, dtype=np.float64) / float(smooth)
        left = smooth // 2
        right = smooth - 1 - left
        spectrum = np.convolve(np.pad(spectrum, (left, right), mode="edge"), kernel, mode="valid")
    return np.arange(k_max + 1), spectrum


def plot_spectrum(
    *,
    frame: str,
    component: str,
    hr: np.ndarray,
    interp: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_dir: Path,
    dpi: int,
    k_max: int = 75,
    lr_nyquist: float = 37.5,
    mid_boundary: float = 56.25,
) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    curves: list[tuple[str, np.ndarray, dict[str, object]]] = [
    ]
    for label in spectrum_method_order(predictions):
        style = matplotlib_spectrum_style(label)
        curves.append((label, predictions[label], style))

    fig = plt.figure(figsize=(9.25, 2.72), constrained_layout=False)
    ax = fig.add_axes([0.145, 0.23, 0.80, 0.64])
    eps = 1e-18
    spectrum_rows = []
    latex_curves: list[tuple[str, np.ndarray, np.ndarray]] = []
    for label, pred, style in curves:
        k, energy = radial_error_spectrum(pred, hr, smooth=3, k_max=k_max)
        mask = k >= 0
        style_kwargs = dict(style)
        marker = style_kwargs.pop("marker", None)
        if marker is None:
            style_kwargs.pop("markevery", None)
            style_kwargs.pop("markeredgewidth", None)
            style_kwargs.pop("markeredgecolor", None)
        elif "markerfacecolor" not in style_kwargs:
            style_kwargs["marker"] = marker
            style_kwargs["markerfacecolor"] = style_kwargs.get("color", "#333333")
        else:
            style_kwargs["marker"] = marker
        ax.semilogy(k[mask], np.maximum(energy[mask], eps), label=spectrum_legend_label(label), **style_kwargs)
        latex_curves.append((label, k[mask], np.maximum(energy[mask], eps)))
        for kk, ee in zip(k, energy):
            spectrum_rows.append({"frame": frame, "component": component, "source": label, "k": int(kk), "error_energy": float(ee)})

    for value, label in [
        (lr_nyquist, "Sparse-grid Nyquist"),
        (mid_boundary, "Transition band"),
    ]:
        ax.axvline(value, color="#666666", linestyle="--", linewidth=0.9, alpha=0.72)

    ax.set_xlabel("FREQUENCY", fontsize=10.2, labelpad=9)
    ax.set_ylabel("AVERAGE ERROR ENERGY", fontsize=9.3, labelpad=7)
    ax.set_xlim(0, k_max)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax.tick_params(axis="both", labelsize=8.1, length=4, width=0.85, pad=2)
    ax.grid(True, which="major", color="#8f8f8f", alpha=0.22, linewidth=0.7)
    ax.grid(True, which="minor", color="#a0a0a0", alpha=0.08, linewidth=0.42)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        fontsize=8.2,
        ncol=5,
        frameon=False,
        borderpad=0.0,
        labelspacing=0.18,
        columnspacing=0.72,
        handlelength=2.0,
        handletextpad=0.42,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"spectrum_{safe_name(component)}_{frame}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    write_csv(spectrum_rows, out_dir / f"spectrum_{safe_name(component)}_{frame}.csv", ["frame", "component", "source", "k", "error_energy"])
    write_spectrum_latex(
        path=out_dir / f"spectrum_{safe_name(component)}_{frame}.tex",
        frame=frame,
        component=component,
        curves=latex_curves,
        lr_nyquist=lr_nyquist,
        mid_boundary=mid_boundary,
        k_max=k_max,
    )
    return png_path


def load_plot_data(
    dataset_root: Path,
    model_maps: dict[str, dict[str, Path]],
    models: list[ModelSpec],
    frame: str,
    component: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    hr_xyz = load_stack(dataset_root, "hr", COMPONENTS, frame)
    sparse_xyz = load_stack(dataset_root, "lr", tuple(f"{name}_sparse" for name in COMPONENTS), frame)
    interp_xyz = load_stack(dataset_root, "lr", tuple(f"{name}_interp" for name in COMPONENTS), frame)
    hr = component_array(hr_xyz, component)
    sparse = component_array(sparse_xyz, component)
    interp = component_array(interp_xyz, component)
    predictions = {}
    for model in models:
        path = model_maps[model.label].get(frame)
        if path is None:
            raise FileNotFoundError(f"Missing {model.label} prediction for plot frame {frame}")
        predictions[model.label] = component_array(load_prediction(path), component)
    return hr, sparse, interp, predictions


def generate_figures(
    dataset_root: Path,
    models: list[ModelSpec],
    model_maps: dict[str, dict[str, Path]],
    frame: str,
    components: list[str],
    out_dir: Path,
    dpi: int,
    zoom_size: int,
    *,
    skip_spectrum: bool,
    skip_paper_blocks: bool,
) -> list[Path]:
    extent, xlabel, ylabel = load_coordinate_extent(dataset_root)
    generated: list[Path] = []
    for component in components:
        if component not in PLOT_COMPONENTS:
            raise ValueError(f"Unsupported plot component {component}. Use one of {PLOT_COMPONENTS}")
        hr, sparse, interp, predictions = load_plot_data(dataset_root, model_maps, models, frame, component)
        generated.append(
            plot_field_row(
                frame=frame,
                component=component,
                hr=hr,
                sparse=sparse,
                interp=interp,
                predictions=predictions,
                extent=extent,
                xlabel=xlabel,
                ylabel=ylabel,
                out_dir=out_dir / "figures",
                dpi=dpi,
            )
        )
        generated.append(
            plot_error_row(
                frame=frame,
                component=component,
                hr=hr,
                interp=interp,
                predictions=predictions,
                extent=extent,
                xlabel=xlabel,
                ylabel=ylabel,
                out_dir=out_dir / "figures",
                dpi=dpi,
            )
        )
        if not skip_spectrum:
            generated.append(
                plot_spectrum(
                    frame=frame,
                    component=component,
                    hr=hr,
                    interp=interp,
                    predictions=predictions,
                    out_dir=out_dir / "figures",
                    dpi=dpi,
                )
            )
        if not skip_paper_blocks:
            generated.append(
                plot_paper_block(
                    frame=frame,
                    component=component,
                    hr=hr,
                    interp=interp,
                    predictions=predictions,
                    out_dir=out_dir / "paper_blocks",
                    dpi=dpi,
                    zoom_size=zoom_size,
                )
            )
        print(f"[figures] {component}: saved {generated[-1]}", flush=True)
    return generated


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    out_dir = args.out_dir.resolve()
    models = resolve_models(parse_csv_list(args.models))
    model_maps = prediction_maps(models)
    components = parse_csv_list(args.components)
    metric_components = parse_csv_list(args.metric_components)

    for component in metric_components:
        if component not in METRIC_COMPONENTS:
            raise ValueError(f"Unsupported metric component {component}. Use one of {METRIC_COMPONENTS}")

    generated: list[Path] = []
    if not args.skip_figures:
        generated = generate_figures(
            dataset_root,
            models,
            model_maps,
            args.frame,
            components,
            out_dir,
            args.dpi,
            args.zoom_size,
            skip_spectrum=args.skip_spectrum,
            skip_paper_blocks=args.skip_paper_blocks,
        )

    if not args.skip_metrics:
        bases = resolve_bases(dataset_root, args.max_frames)
        summary_rows, per_frame_rows = evaluate_models(
            dataset_root,
            models,
            model_maps,
            bases,
            metric_components,
            args.active_threshold,
            out_dir,
        )
        print(f"[saved] {out_dir / 'metrics_summary.csv'}")
        print(f"[saved] {out_dir / 'metrics_per_frame.csv'}")
        print(f"[saved] {out_dir / 'metrics_summary.md'}")
        print(f"[metrics] summary rows: {len(summary_rows)}, per-frame rows: {len(per_frame_rows)}")

    if generated:
        print(f"[figures] saved {len(generated)} figure files under {out_dir / 'figures'}")


if __name__ == "__main__":
    main()
