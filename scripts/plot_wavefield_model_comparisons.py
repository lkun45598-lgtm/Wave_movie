#!/usr/bin/env python3
"""Render mapped LR/HR/SR/error comparisons for NZ wavefield models."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


COMPONENTS = ("Vx", "Vy", "Vz")
LR_SHAPE = (50, 37, 3)
HR_SHAPE = (200, 148, 3)
EXPECTED_MODELS = {
    "edm": "EDM",
    "fno": "FNO",
    "unet": "U-Net",
    "wavelet_resshift": "Wavelet-ResShift (Ours)",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIRECT_RENDERER_PATH = PROJECT_ROOT / "scripts/02_plot_wavefield_snapshots_direct.py"
INFERENCE_HELPER_PATH = PROJECT_ROOT / "scripts/viz_nz_wavelet_resshift_multiframe.py"
UNET_COMPAT_PATH = PROJECT_ROOT / "scripts/unet2d_checkpoint_compat.py"
DEFAULT_VISUALIZATION_ROOT = (
    PROJECT_ROOT / "outputs/nz_offset2_fulltest_visualizations_20260727"
)
DEFAULT_TOPOGRAPHY = PROJECT_ROOT / "assets/topo_coordintaes_NZL_utm.dat"


@dataclass(frozen=True)
class RunSpec:
    slug: str
    model_label: str
    run_dir: Path
    checkpoint: Path
    metrics_path: Path


@dataclass(frozen=True)
class FrameResult:
    frame: int
    lr: np.ndarray
    hr: np.ndarray
    sr: np.ndarray
    lon_lr: np.ndarray
    lat_lr: np.ndarray
    lon_hr: np.ndarray
    lat_hr: np.ndarray
    components: tuple[str, ...]


@dataclass(frozen=True)
class ModelCache:
    model_label: str
    case_name: str
    results: tuple[FrameResult, ...]


def validate_frame_result(result: FrameResult) -> None:
    if result.lr.shape != LR_SHAPE:
        raise ValueError(f"LR shape must be {LR_SHAPE}, got {result.lr.shape}")
    if result.hr.shape != HR_SHAPE:
        raise ValueError(f"HR shape must be {HR_SHAPE}, got {result.hr.shape}")
    if result.sr.shape != HR_SHAPE:
        raise ValueError(f"SR shape must be {HR_SHAPE}, got {result.sr.shape}")
    if tuple(result.components) != COMPONENTS:
        raise ValueError(f"components must be {COMPONENTS}, got {result.components}")

    coordinate_shapes = {
        "lon_lr": (LR_SHAPE[1],),
        "lat_lr": (LR_SHAPE[0],),
        "lon_hr": (HR_SHAPE[1],),
        "lat_hr": (HR_SHAPE[0],),
    }
    for name, expected_shape in coordinate_shapes.items():
        coordinate = np.asarray(getattr(result, name))
        if coordinate.shape != expected_shape:
            raise ValueError(f"{name} shape must be {expected_shape}, got {coordinate.shape}")
        if not np.isfinite(coordinate).all():
            raise ValueError(f"{name} contains non-finite values")

    for name in ("lr", "hr", "sr"):
        values = np.asarray(getattr(result, name))
        if not np.isfinite(values).all():
            raise ValueError(f"{name.upper()} contains non-finite values")


def save_model_cache(
    cache_path: Path,
    model_label: str,
    case_name: str,
    results: tuple[FrameResult, ...],
    source_spec: RunSpec | None = None,
) -> None:
    if not results:
        raise ValueError("cannot cache an empty result sequence")
    for result in results:
        validate_frame_result(result)

    first = results[0]
    for result in results[1:]:
        for name in ("lon_lr", "lat_lr", "lon_hr", "lat_hr"):
            if not np.array_equal(getattr(result, name), getattr(first, name)):
                raise ValueError(f"{name} changes between cached frames")
        if result.components != first.components:
            raise ValueError("components change between cached frames")

    cache_path = cache_path.resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=cache_path.parent,
        prefix=f".{cache_path.stem}.",
        suffix=".npz",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        provenance = cache_provenance(source_spec) if source_spec is not None else {}
        np.savez_compressed(
            temporary,
            model_label=np.asarray(model_label),
            case_name=np.asarray(case_name),
            frames=np.asarray([result.frame for result in results], dtype=np.int32),
            lr=np.stack([result.lr for result in results]),
            hr=np.stack([result.hr for result in results]),
            sr=np.stack([result.sr for result in results]),
            lon_lr=first.lon_lr,
            lat_lr=first.lat_lr,
            lon_hr=first.lon_hr,
            lat_hr=first.lat_hr,
            components=np.asarray(first.components),
            source_run_dir=np.asarray(provenance.get("run_dir", "")),
            source_checkpoint=np.asarray(provenance.get("checkpoint", "")),
            source_checkpoint_size=np.asarray(provenance.get("checkpoint_size", -1), dtype=np.int64),
            source_checkpoint_mtime_ns=np.asarray(
                provenance.get("checkpoint_mtime_ns", -1), dtype=np.int64
            ),
            source_config_sha256=np.asarray(provenance.get("config_sha256", "")),
        )
    temporary_path.replace(cache_path)


def load_model_cache(
    cache_path: Path,
    expected_frames: tuple[int, ...],
    expected_spec: RunSpec | None = None,
) -> ModelCache:
    cache_path = cache_path.resolve()
    if not cache_path.is_file():
        raise FileNotFoundError(f"model cache does not exist: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as payload:
        if expected_spec is not None:
            expected = cache_provenance(expected_spec)
            stored = {
                "run_dir": str(payload["source_run_dir"].item()),
                "checkpoint": str(payload["source_checkpoint"].item()),
                "checkpoint_size": int(payload["source_checkpoint_size"].item()),
                "checkpoint_mtime_ns": int(payload["source_checkpoint_mtime_ns"].item()),
                "config_sha256": str(payload["source_config_sha256"].item()),
            }
            if stored != expected:
                raise ValueError(
                    f"cache provenance does not match current run/checkpoint: {cache_path}"
                )
        frames = tuple(int(frame) for frame in payload["frames"].tolist())
        if frames != tuple(expected_frames):
            raise ValueError(f"cached frames {frames} do not match requested {expected_frames}")

        components = tuple(str(value) for value in payload["components"].tolist())
        results = tuple(
            FrameResult(
                frame=frame,
                lr=payload["lr"][index].copy(),
                hr=payload["hr"][index].copy(),
                sr=payload["sr"][index].copy(),
                lon_lr=payload["lon_lr"].copy(),
                lat_lr=payload["lat_lr"].copy(),
                lon_hr=payload["lon_hr"].copy(),
                lat_hr=payload["lat_hr"].copy(),
                components=components,
            )
            for index, frame in enumerate(frames)
        )
        model_label = str(payload["model_label"].item())
        case_name = str(payload["case_name"].item())

    for result in results:
        validate_frame_result(result)
    return ModelCache(model_label=model_label, case_name=case_name, results=results)


def cache_provenance(spec: RunSpec) -> dict[str, str | int]:
    checkpoint_stat = spec.checkpoint.stat()
    config_path = spec.run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"run config does not exist: {config_path}")
    return {
        "run_dir": str(spec.run_dir.resolve()),
        "checkpoint": str(spec.checkpoint.resolve()),
        "checkpoint_size": checkpoint_stat.st_size,
        "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }


def load_direct_renderer():
    module_name = "wavefield_snapshot_direct_renderer"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, DIRECT_RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load direct renderer: {DIRECT_RENDERER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    font_root = Path("/usr/share/fonts/truetype/dejavu")
    font_mapping = {
        "FONT_SERIF": font_root / "DejaVuSerif.ttf",
        "FONT_SERIF_BOLD": font_root / "DejaVuSerif-Bold.ttf",
        "FONT_SERIF_ITALIC": font_root / "DejaVuSerif-Italic.ttf",
        "FONT_SANS": font_root / "DejaVuSans.ttf",
        "FONT_SANS_BOLD": font_root / "DejaVuSans-Bold.ttf",
    }
    for attribute, font_path in font_mapping.items():
        if font_path.is_file():
            setattr(module, attribute, str(font_path))
    return module


def load_inference_helper():
    module_name = "wavefield_multiframe_inference_helper"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, INFERENCE_HELPER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load inference helper: {INFERENCE_HELPER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_checkpoint_compatible_unet():
    module_name = "wavefield_unet2d_checkpoint_compat"
    existing = sys.modules.get(module_name)
    if existing is None:
        spec = importlib.util.spec_from_file_location(module_name, UNET_COMPAT_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load UNet checkpoint compatibility model: {UNET_COMPAT_PATH}")
        existing = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = existing
        spec.loader.exec_module(existing)
    return existing.UNet2dCheckpointCompat


def resample_native_grid_nearest(
    values: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    extent: tuple[float, float, float, float],
    width: int,
    height: int,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = extent
    target_x = np.linspace(xmin, xmax, width)
    target_y = np.linspace(ymax, ymin, height)
    columns = np.abs(target_x[:, None] - x_grid[None, :]).argmin(axis=1)
    rows = np.abs(target_y[:, None] - y_grid[None, :]).argmin(axis=1)
    return np.asarray(values, dtype=np.float32)[np.ix_(rows, columns)]


def blend_normalized_field(direct, base: np.ndarray, normalized: np.ndarray) -> np.ndarray:
    overlay = direct.signed_colormap(normalized)
    alpha = np.clip(
        direct.ALPHA_BASE
        + (direct.ALPHA_MAX - direct.ALPHA_BASE)
        * np.abs(normalized) ** direct.ALPHA_POWER,
        0,
        direct.ALPHA_MAX,
    )
    alpha[np.abs(normalized) < direct.MIN_VISIBLE_NORM] = 0.0
    return direct.alpha_blend(base, overlay, alpha)


def draw_error_colorbar(
    direct,
    draw: ImageDraw.ImageDraw,
    figure: Image.Image,
    left: int,
    top: int,
    width: int,
    height: int,
) -> None:
    gradient = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    bar = np.repeat(direct.signed_colormap(gradient), height, axis=0)
    figure.paste(Image.fromarray(bar, mode="RGB"), (left, top))
    draw.rectangle((left, top, left + width, top + height), outline=(30, 30, 30), width=1)
    label_font = direct.font(direct.FONT_SANS, 20)
    tick_font = direct.font(direct.FONT_SANS, 17)
    draw.text((left, top - 30), "|SR - HR| / vmax", font=label_font, fill=(0, 0, 0))
    for fraction, label in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
        x_position = left + int(width * fraction)
        draw.line((x_position, top + height, x_position, top + height + 6), fill=(0, 0, 0), width=1)
        bounds = draw.textbbox((0, 0), label, font=tick_font)
        draw.text(
            (x_position - (bounds[2] - bounds[0]) // 2, top + height + 8),
            label,
            font=tick_font,
            fill=(0, 0, 0),
        )


def render_model_component(
    cache: ModelCache,
    component: str,
    topography_path: Path,
    output_path: Path,
    vmax: float,
    extent: tuple[float, float, float, float] | None = None,
    panel_width: int = 560,
    panel_height: int = 720,
    source_spec: RunSpec | None = None,
) -> Path:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component {component!r}; expected one of {COMPONENTS}")
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    if not cache.results:
        raise ValueError("cannot render an empty model cache")
    for result in cache.results:
        validate_frame_result(result)

    direct = load_direct_renderer()
    topography = direct.read_topography(Path(topography_path))
    first = cache.results[0]
    if extent is None:
        x_mesh, y_mesh = np.meshgrid(first.lon_hr, first.lat_hr)
        geometry = direct.Geometry(x=x_mesh.reshape(-1), y=y_mesh.reshape(-1))
        extent = direct.compute_extent(geometry, topography)
    extent = tuple(float(value) for value in extent)

    topo_x, topo_y, topo_z = topography
    topo_panel = direct.resample_regular_grid(
        topo_z,
        topo_x,
        topo_y,
        extent,
        panel_width,
        panel_height,
    )
    base = direct.terrain_rgb(topo_panel)

    column_names = ("Raw LR (50 x 37)", "HR truth", f"{cache.model_label} SR", "|SR - HR|")
    column_keys = ("raw_lr", "hr", "sr", "absolute_error")
    column_count = len(column_names)
    row_count = len(cache.results)
    margin_left = 122
    margin_right = 48
    margin_top = 118
    margin_bottom = 205
    gap_x = 12
    gap_y = 12
    figure_width = margin_left + column_count * panel_width + (column_count - 1) * gap_x + margin_right
    figure_height = margin_top + row_count * panel_height + (row_count - 1) * gap_y + margin_bottom
    figure = Image.new("RGB", (figure_width, figure_height), (255, 255, 252))
    draw = ImageDraw.Draw(figure)
    title_font = direct.font(direct.FONT_SERIF_BOLD, 30)
    column_font = direct.font(direct.FONT_SANS_BOLD, 23)
    row_font = direct.font(direct.FONT_SANS_BOLD, 21)
    title = f"{cache.case_name} - {component} - {cache.model_label} 4x reconstruction"
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((figure_width - (title_bounds[2] - title_bounds[0])) // 2, 18),
        title,
        font=title_font,
        fill=(0, 0, 0),
    )
    for column, column_name in enumerate(column_names):
        left = margin_left + column * (panel_width + gap_x)
        bounds = draw.textbbox((0, 0), column_name, font=column_font)
        draw.text(
            (left + (panel_width - (bounds[2] - bounds[0])) // 2, 70),
            column_name,
            font=column_font,
            fill=(0, 0, 0),
        )

    component_index = COMPONENTS.index(component)
    for row, result in enumerate(cache.results):
        top = margin_top + row * (panel_height + gap_y)
        row_label = f"Frame {result.frame}"
        row_label_image = Image.new("RGBA", (220, 40), (255, 255, 255, 0))
        row_label_draw = ImageDraw.Draw(row_label_image)
        row_label_draw.text((0, 0), row_label, font=row_font, fill=(0, 0, 0))
        row_label_image = row_label_image.rotate(90, expand=True)
        figure.paste(
            row_label_image.convert("RGB"),
            (12, top + (panel_height - row_label_image.height) // 2),
        )

        lr_values = result.lr[..., component_index]
        hr_values = result.hr[..., component_index]
        sr_values = result.sr[..., component_index]
        error_values = np.abs(sr_values - hr_values)
        lr_norm = np.clip(
            resample_native_grid_nearest(
                lr_values,
                result.lon_lr,
                result.lat_lr,
                extent,
                panel_width,
                panel_height,
            )
            / vmax,
            -1.0,
            1.0,
        )
        hr_norm = direct.resample_regular_grid(
            np.clip(hr_values / vmax, -1.0, 1.0),
            result.lon_hr,
            result.lat_hr,
            extent,
            panel_width,
            panel_height,
        )
        sr_norm = direct.resample_regular_grid(
            np.clip(sr_values / vmax, -1.0, 1.0),
            result.lon_hr,
            result.lat_hr,
            extent,
            panel_width,
            panel_height,
        )
        error_norm = direct.resample_regular_grid(
            np.clip(error_values / vmax, 0.0, 1.0),
            result.lon_hr,
            result.lat_hr,
            extent,
            panel_width,
            panel_height,
        )
        hr_norm = direct.smooth_signed_norm(hr_norm, direct.INTERPOLATION_SMOOTHING_RADIUS)
        sr_norm = direct.smooth_signed_norm(sr_norm, direct.INTERPOLATION_SMOOTHING_RADIUS)
        normalized_panels = (lr_norm, hr_norm, sr_norm, error_norm)

        for column, normalized in enumerate(normalized_panels):
            left = margin_left + column * (panel_width + gap_x)
            panel_rgb = blend_normalized_field(direct, base, normalized)
            figure.paste(Image.fromarray(panel_rgb, mode="RGB"), (left, top))
            panel_box = (left, top, panel_width, panel_height)
            direct.draw_contour_level(
                draw,
                topo_panel,
                panel_box,
                -3000.0,
                direct.ISOBATH_3000_COLOR,
                1,
                stride=5,
            )
            direct.draw_contour_level(
                draw,
                topo_panel,
                panel_box,
                -1000.0,
                direct.ISOBATH_1000_COLOR,
                1,
                stride=5,
            )
            direct.draw_contour_level(
                draw,
                topo_panel,
                panel_box,
                0.0,
                direct.COASTLINE_COLOR,
                2,
                stride=3,
            )
            direct.draw_panel_frame(
                draw,
                panel_box,
                extent,
                label="",
                time_s=float(result.frame) * 4.0,
                is_left=(column == 0),
                is_bottom=(row == row_count - 1),
            )
            if row == row_count - 1 and column == 0 and extent[1] - extent[0] >= 200_000:
                direct.draw_scale_bar(draw, panel_box, extent)

    panel_bottom = margin_top + row_count * panel_height + (row_count - 1) * gap_y
    direct.draw_axis_labels(
        draw,
        figure,
        figure_width,
        panel_bottom,
        margin_top + (row_count * panel_height + (row_count - 1) * gap_y) // 2,
    )
    bar_width = min(660, (figure_width - margin_left - margin_right - 80) // 2)
    bar_top = panel_bottom + 95
    direct.draw_colorbar(draw, figure, margin_left + 50, bar_top, bar_width, direct.COLORBAR_H)
    error_left = figure_width - margin_right - 50 - bar_width
    draw_error_colorbar(direct, draw, figure, error_left, bar_top, bar_width, direct.COLORBAR_H)

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.save(output_path, dpi=(direct.FIGURE_DPI, direct.FIGURE_DPI))
    metadata_path = output_path.with_suffix(".json")
    metadata = {
        "model": cache.model_label,
        "case": cache.case_name,
        "component": component,
        "frames": [result.frame for result in cache.results],
        "times_s": [float(result.frame) * 4.0 for result in cache.results],
        "columns": list(column_keys),
        "lr_shape": list(LR_SHAPE),
        "hr_shape": list(HR_SHAPE),
        "lr_rendering": "nearest_native_grid",
        "hr_sr_rendering": "bilinear_display_interpolation",
        "interpolation_smoothing_radius_panel_px": float(
            direct.INTERPOLATION_SMOOTHING_RADIUS
        ),
        "error": "absolute_sr_minus_hr",
        "vmax": float(vmax),
        "extent_utm_m": list(extent),
        "topography_file": str(Path(topography_path).resolve()),
        "color_convention": "red_positive_blue_negative_white_zero",
    }
    if source_spec is not None:
        metadata["source"] = cache_provenance(source_spec)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata_path


def discover_runs(visualization_root: Path) -> list[RunSpec]:
    visualization_root = visualization_root.resolve()
    if not visualization_root.is_dir():
        raise FileNotFoundError(f"visualization root does not exist: {visualization_root}")

    metrics_paths = sorted(visualization_root.glob("*/*_metrics.json"))
    if not metrics_paths:
        raise FileNotFoundError(f"no model metrics JSON files found in: {visualization_root}")

    specs = []
    for metrics_path in metrics_paths:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        missing = [key for key in ("run_dir", "checkpoint", "model") if key not in payload]
        if missing:
            raise KeyError(f"missing keys {missing} in metrics JSON: {metrics_path}")

        run_dir = Path(payload["run_dir"])
        if not run_dir.is_absolute():
            run_dir = metrics_path.parent / run_dir
        run_dir = run_dir.resolve()
        checkpoint = Path(payload["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = run_dir / checkpoint
        checkpoint = checkpoint.resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"run directory does not exist: {run_dir}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")

        specs.append(
            RunSpec(
                slug=metrics_path.parent.name,
                model_label=str(payload["model"]),
                run_dir=run_dir,
                checkpoint=checkpoint,
                metrics_path=metrics_path.resolve(),
            )
        )

    return specs


def validate_required_runs(specs: tuple[RunSpec, ...] | list[RunSpec]) -> None:
    actual = {spec.slug: spec.model_label for spec in specs}
    if len(actual) != len(specs) or actual != EXPECTED_MODELS:
        raise ValueError(
            f"model manifest must be exactly {EXPECTED_MODELS}, got {actual}"
        )


def parse_frames(raw_frames: str) -> tuple[int, ...]:
    frames = tuple(int(value.strip()) for value in raw_frames.split(",") if value.strip())
    if not frames:
        raise ValueError("at least one frame is required")
    if len(set(frames)) != len(frames):
        raise ValueError(f"duplicate frame indices are not allowed: {frames}")
    return frames


def resolve_sample_indices(
    filenames: tuple[str, ...] | list[str],
    case_name: str,
    frames: tuple[int, ...],
) -> tuple[int, ...]:
    filename_to_index = {str(filename): index for index, filename in enumerate(filenames)}
    requested_names = tuple(f"{case_name}_{frame:06d}" for frame in frames)
    missing = [name for name in requested_names if name not in filename_to_index]
    if missing:
        raise ValueError(f"requested frames are absent from the test split: {missing}")
    return tuple(filename_to_index[name] for name in requested_names)


def as_numpy(values) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def select_cuda_device(torch_module, device: int) -> None:
    if torch_module.cuda.is_available():
        torch_module.cuda.set_device(device)


def reconstruct_model(
    spec: RunSpec,
    case_name: str,
    frames: tuple[int, ...],
    device: int,
) -> ModelCache:
    helper = load_inference_helper()
    import torch

    select_cuda_device(torch, device)
    if spec.model_label == "UNet2D":
        import models

        compatible_unet = load_checkpoint_compatible_unet()
        models.UNet2d = compatible_unet
        models._model_dict["UNet2d"] = compatible_unet
    trainer, model_label = helper.build_trainer(spec.run_dir, spec.checkpoint, device)
    dataset = trainer.test_loader.dataset
    if dataset.filenames is None:
        raise RuntimeError(f"test dataset for {model_label} does not expose filenames")
    indices = resolve_sample_indices(tuple(str(name) for name in dataset.filenames), case_name, frames)
    components = tuple(str(name) for name in dataset.dyn_vars)
    coordinates = {
        "lon_lr": as_numpy(dataset.lon_lr).astype(np.float32, copy=False),
        "lat_lr": as_numpy(dataset.lat_lr).astype(np.float32, copy=False),
        "lon_hr": as_numpy(dataset.lon_hr).astype(np.float32, copy=False),
        "lat_hr": as_numpy(dataset.lat_hr).astype(np.float32, copy=False),
    }

    results = []
    with torch.no_grad():
        for position, (frame, sample_index) in enumerate(zip(frames, indices, strict=True), start=1):
            print(
                f"[{spec.slug}] reconstructing {case_name} frame {frame} "
                f"({position}/{len(frames)})",
                flush=True,
            )
            reconstruction = trainer._reconstruct_full_image(sample_index)
            result = FrameResult(
                frame=frame,
                lr=np.asarray(reconstruction["lr"], dtype=np.float32),
                hr=np.asarray(reconstruction["hr"], dtype=np.float32),
                sr=np.asarray(reconstruction["sr"], dtype=np.float32),
                components=components,
                **coordinates,
            )
            validate_frame_result(result)
            results.append(result)

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ModelCache(model_label=model_label, case_name=case_name, results=tuple(results))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render mapped raw-LR/HR/SR/absolute-error NZ wavefield comparisons."
    )
    parser.add_argument(
        "--visualization-root",
        type=Path,
        default=DEFAULT_VISUALIZATION_ROOT,
        help="Directory containing one metrics JSON per model subdirectory.",
    )
    parser.add_argument(
        "--topography",
        type=Path,
        default=DEFAULT_TOPOGRAPHY,
        help="Regular x-y-elevation .dat grid used by the direct snapshot renderer.",
    )
    parser.add_argument("--case", default="S1.HNCZ")
    parser.add_argument("--frames", default="10,20,30,40,50")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index when available.")
    parser.add_argument("--vmax", type=float, default=5.0e-3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to VISUALIZATION_ROOT/direct_wavefield_snapshots.",
    )
    parser.add_argument(
        "--force-reconstruction",
        action="store_true",
        help="Ignore valid per-model NPZ caches and run inference again.",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    frames = parse_frames(arguments.frames)
    visualization_root = arguments.visualization_root.resolve()
    topography_path = arguments.topography.resolve()
    if not topography_path.is_file():
        raise FileNotFoundError(f"topography file does not exist: {topography_path}")
    if arguments.vmax <= 0:
        raise ValueError("--vmax must be positive")

    output_dir = (
        arguments.output_dir.resolve()
        if arguments.output_dir is not None
        else visualization_root / "direct_wavefield_snapshots"
    )
    cache_dir = output_dir / "_cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    specs = discover_runs(visualization_root)
    validate_required_runs(specs)

    for spec in specs:
        frame_token = "-".join(str(frame) for frame in frames)
        cache_path = cache_dir / f"{spec.slug}_{arguments.case}_{frame_token}.npz"
        if cache_path.is_file() and not arguments.force_reconstruction:
            print(f"[{spec.slug}] loading cache: {cache_path}", flush=True)
            try:
                cache = load_model_cache(
                    cache_path,
                    expected_frames=frames,
                    expected_spec=spec,
                )
                if cache.model_label != spec.model_label or cache.case_name != arguments.case:
                    raise ValueError(f"cache identity does not match run metadata: {cache_path}")
            except (KeyError, ValueError) as error:
                print(f"[{spec.slug}] invalid cache ({error}); reconstructing", flush=True)
                cache = reconstruct_model(spec, arguments.case, frames, arguments.device)
                save_model_cache(
                    cache_path,
                    cache.model_label,
                    cache.case_name,
                    cache.results,
                    source_spec=spec,
                )
        else:
            cache = reconstruct_model(spec, arguments.case, frames, arguments.device)
            save_model_cache(
                cache_path,
                cache.model_label,
                cache.case_name,
                cache.results,
                source_spec=spec,
            )
            print(f"[{spec.slug}] saved cache: {cache_path}", flush=True)

        model_output_dir = output_dir / spec.slug
        for component in COMPONENTS:
            output_path = model_output_dir / (
                f"{arguments.case}_{component}_rawLR_HR_SR_absError_direct.png"
            )
            metadata_path = render_model_component(
                cache=cache,
                component=component,
                topography_path=topography_path,
                output_path=output_path,
                vmax=arguments.vmax,
                source_spec=spec,
            )
            print(f"[{spec.slug}] wrote: {output_path}", flush=True)
            print(f"[{spec.slug}] wrote: {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
