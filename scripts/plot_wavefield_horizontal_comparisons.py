#!/usr/bin/env python3
"""Render landscape NZ wavefield model-comparison figures."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_RENDERER_PATH = PROJECT_ROOT / "scripts/plot_wavefield_model_comparisons.py"
DEFAULT_TOPOGRAPHY = PROJECT_ROOT / "assets/topo_coordintaes_NZL_utm.dat"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/nz_horizontal_comparisons_20260801"
APPROVED_FRAMES = (10, 20, 30, 40, 50)
PUBLICATION_FONT_SIZES = {
    "main_title": 46,
    "heading": 34,
    "row_label": 38,
    "transposed_row_label": 44,
    "axis_label": 34,
    "tick_label": 26,
    "colorbar_title": 34,
    "colorbar_tick": 24,
    "scale_bar": 22,
}
AXIS_LABELS = (
    "Projected x coordinate (km)",
    "Projected y coordinate (km)",
)
WAVEFIELD_COLORBAR_TITLE = "Normalized u_y displacement (u_y / u_max)"
ERROR_COLORBAR_TITLE = (
    "Normalized absolute displacement error (|u_pred - u_ref| / u_max)"
)
COMPONENT_DISPLAY = {"Vx": "u_x", "Vy": "u_y", "Vz": "u_z"}
NATIVE_LR_HEADING = "Native LR Input (50 × 37)"
TRANSPOSED_ROW_LABELS = (
    NATIVE_LR_HEADING,
    "HR Reference",
    "Wavelet-ResShift Reconstruction",
    "Absolute Error |SR − HR|",
)
FIVE_MODEL_ROW_LABELS = ("Reconstruction", "Absolute Error")
FIVE_MODEL_CACHE_LABELS = (
    "Bicubic",
    "EDM",
    "FNO",
    "UNet",
    "Wavelet-ResShift (ours)",
)
TEN_MODEL_CACHE_LABELS = (
    "Bicubic",
    "EDM",
    "FNO",
    "UNet",
    "EDSR",
    "SwinIR",
    "MWCNN",
    "HAT",
    "DRCT",
    "Wavelet-ResShift (ours)",
)
FIVE_MODEL_DISPLAY_LABELS = (
    "Bicubic",
    "EDM",
    "FNO",
    "U-Net",
    "Wavelet-ResShift (Ours)",
)
MODEL_DISPLAY_LABELS = dict(
    zip(FIVE_MODEL_CACHE_LABELS, FIVE_MODEL_DISPLAY_LABELS, strict=True)
)
MODEL_DISPLAY_LABELS.update(
    {
        "EDSR": "EDSR",
        "SwinIR": "SwinIR",
        "MWCNN": "MWCNN",
        "HAT": "HAT",
        "DRCT": "DRCT",
    }
)
APPROVED_RUNS = (
    ("edm", "EDM", "outputs/nz_wavefield_edm_xyz_4x_f5to59"),
    (
        "fno",
        "FNO",
        "outputs/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59_20260729_095631",
    ),
    ("unet", "UNet", "outputs/nz_wavefield_unet2d_xyz_4x_f5to59"),
    (
        "wavelet_resshift",
        "Wavelet-ResShift (ours)",
        "outputs/ablation/c2_no_wavefront_20260808_074238",
    ),
)


def validate_approved_frames(frames: tuple[int, ...]) -> tuple[int, ...]:
    frames = tuple(int(frame) for frame in frames)
    if frames != APPROVED_FRAMES:
        raise ValueError(
            f"horizontal comparison requires exactly frames {APPROVED_FRAMES}, got {frames}"
        )
    return frames


def write_artifact_pair_atomic(
    figure,
    output_path: Path,
    metadata: dict,
    dpi: tuple[int, int],
) -> Path:
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output_path.with_suffix(".json")
    payload = json.dumps(metadata, indent=2)
    temporary_image = None
    temporary_metadata = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=output_path.suffix,
            delete=False,
        ) as image_file:
            temporary_image = Path(image_file.name)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=".json",
            delete=False,
        ) as metadata_file:
            temporary_metadata = Path(metadata_file.name)
            metadata_file.write(payload)
            metadata_file.flush()

        figure.save(temporary_image, dpi=dpi)
        temporary_image.replace(output_path)
        temporary_metadata.replace(metadata_path)
    finally:
        if temporary_image is not None:
            temporary_image.unlink(missing_ok=True)
        if temporary_metadata is not None:
            temporary_metadata.unlink(missing_ok=True)
    return metadata_path


def load_core_renderer():
    module_name = "plot_wavefield_model_comparisons"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, CORE_RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load comparison renderer: {CORE_RENDERER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_run_specs(
    project_root: Path = PROJECT_ROOT,
    run_directories: dict[str, Path] | None = None,
):
    core = load_core_renderer()
    run_directories = run_directories or {}
    specs = []
    for slug, model_label, relative_run_dir in APPROVED_RUNS:
        requested_run_dir = Path(run_directories.get(slug, relative_run_dir))
        if requested_run_dir.is_absolute():
            run_dir = requested_run_dir.resolve()
        else:
            run_dir = (Path(project_root) / requested_run_dir).resolve()
        config_path = run_dir / "config.yaml"
        checkpoint = run_dir / "best_model.pth"
        if not run_dir.is_dir():
            raise FileNotFoundError(f"run directory does not exist: {run_dir}")
        if not config_path.is_file():
            raise FileNotFoundError(f"run config does not exist: {config_path}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
        specs.append(
            core.RunSpec(
                slug=slug,
                model_label=model_label,
                run_dir=run_dir,
                checkpoint=checkpoint,
                metrics_path=config_path,
            )
        )
    return tuple(specs)


def validate_aligned_caches(caches) -> None:
    caches = tuple(caches)
    if not caches:
        raise ValueError("at least one model cache is required")
    core = load_core_renderer()
    reference_cache = caches[0]
    if not reference_cache.results:
        raise ValueError("model caches cannot be empty")
    for result in reference_cache.results:
        core.validate_frame_result(result)
    reference_frames = tuple(result.frame for result in reference_cache.results)

    for cache in caches[1:]:
        if cache.case_name != reference_cache.case_name:
            raise ValueError(
                f"case_name mismatch: {cache.case_name!r} != {reference_cache.case_name!r}"
            )
        frames = tuple(result.frame for result in cache.results)
        if frames != reference_frames:
            raise ValueError(f"frames mismatch: {frames} != {reference_frames}")
        for index, (reference, candidate) in enumerate(
            zip(reference_cache.results, cache.results, strict=True)
        ):
            core.validate_frame_result(candidate)
            if candidate.components != reference.components:
                raise ValueError(f"components mismatch at frame {reference.frame}")
            for field in ("lr", "hr", "lon_lr", "lat_lr", "lon_hr", "lat_hr"):
                if not np.array_equal(getattr(candidate, field), getattr(reference, field)):
                    raise ValueError(
                        f"{field} mismatch for {cache.model_label} at frame "
                        f"{reference_frames[index]}"
                    )


def build_bicubic_cache(reference_cache):
    import torch
    import torch.nn.functional as torch_functional

    core = load_core_renderer()
    if not reference_cache.results:
        raise ValueError("cannot build Bicubic from an empty cache")
    results = []
    for reference in reference_cache.results:
        core.validate_frame_result(reference)
        lr_tensor = torch.from_numpy(np.asarray(reference.lr, dtype=np.float32)).permute(
            2, 0, 1
        )[None]
        sr_tensor = torch_functional.interpolate(
            lr_tensor,
            size=core.HR_SHAPE[:2],
            mode="bicubic",
            align_corners=False,
        )
        sr = sr_tensor[0].permute(1, 2, 0).cpu().numpy().astype(np.float32, copy=False)
        result = core.FrameResult(
            frame=reference.frame,
            lr=reference.lr.copy(),
            hr=reference.hr.copy(),
            sr=sr,
            lon_lr=reference.lon_lr.copy(),
            lat_lr=reference.lat_lr.copy(),
            lon_hr=reference.lon_hr.copy(),
            lat_hr=reference.lat_hr.copy(),
            components=reference.components,
        )
        core.validate_frame_result(result)
        results.append(result)
    return core.ModelCache(
        model_label="Bicubic",
        case_name=reference_cache.case_name,
        results=tuple(results),
    )


def prepare_map_resources(
    cache,
    topography_path: Path,
    panel_width: int,
    panel_height: int,
    extent: tuple[float, float, float, float] | None = None,
):
    core = load_core_renderer()
    direct = core.load_direct_renderer()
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
    return direct, extent, topo_panel, direct.terrain_rgb(topo_panel)


def normalized_frame_panels(
    result,
    component: str,
    vmax: float,
    extent: tuple[float, float, float, float],
    panel_width: int,
    panel_height: int,
):
    core = load_core_renderer()
    direct = core.load_direct_renderer()
    component_index = core.COMPONENTS.index(component)
    lr_values = result.lr[..., component_index]
    hr_values = result.hr[..., component_index]
    sr_values = result.sr[..., component_index]
    error_values = np.abs(sr_values - hr_values)
    lr_norm = np.clip(
        core.resample_native_grid_nearest(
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
    return lr_norm, hr_norm, sr_norm, error_norm


def draw_mapped_panel(
    direct,
    core,
    figure: Image.Image,
    draw: ImageDraw.ImageDraw,
    normalized: np.ndarray,
    base: np.ndarray,
    topo_panel: np.ndarray,
    panel_box: tuple[int, int, int, int],
    extent: tuple[float, float, float, float],
    time_s: float,
    is_left: bool,
    is_bottom: bool,
    draw_scale: bool = False,
) -> None:
    left, top, panel_width, panel_height = panel_box
    panel_rgb = core.blend_normalized_field(direct, base, normalized)
    figure.paste(Image.fromarray(panel_rgb, mode="RGB"), (left, top))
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
        time_s=time_s,
        is_left=is_left,
        is_bottom=is_bottom,
        show_time=False,
        tick_font_size=PUBLICATION_FONT_SIZES["tick_label"],
    )
    if draw_scale and extent[1] - extent[0] >= 200_000:
        direct.draw_scale_bar(
            draw,
            panel_box,
            extent,
            font_size=PUBLICATION_FONT_SIZES["scale_bar"],
        )


def draw_publication_axis_labels(
    direct,
    draw: ImageDraw.ImageDraw,
    figure: Image.Image,
    panel_left: int,
    panel_right: int,
    panel_bottom: int,
    panel_mid_y: int,
) -> None:
    axis_font = direct.font(
        direct.FONT_SANS,
        PUBLICATION_FONT_SIZES["axis_label"],
    )
    x_label = AXIS_LABELS[0]
    x_bounds = draw.textbbox((0, 0), x_label, font=axis_font)
    x_width = x_bounds[2] - x_bounds[0]
    draw.text(
        ((panel_left + panel_right - x_width) // 2, panel_bottom + 52),
        x_label,
        font=axis_font,
        fill=(0, 0, 0),
    )

    y_label = AXIS_LABELS[1]
    y_bounds = draw.textbbox((0, 0), y_label, font=axis_font)
    y_width = y_bounds[2] - y_bounds[0]
    y_height = y_bounds[3] - y_bounds[1]
    y_canvas = Image.new("RGB", (y_width + 12, y_height + 12), (255, 255, 252))
    y_draw = ImageDraw.Draw(y_canvas)
    y_draw.text((6 - y_bounds[0], 6 - y_bounds[1]), y_label, font=axis_font, fill=(0, 0, 0))
    y_canvas = y_canvas.rotate(90, expand=True, fillcolor=(255, 255, 252))
    figure.paste(y_canvas, (20, panel_mid_y - y_canvas.height // 2))


def draw_publication_colorbar(
    direct,
    draw: ImageDraw.ImageDraw,
    figure: Image.Image,
    left: int,
    top: int,
    width: int,
    height: int,
    title: str,
    absolute_error: bool,
) -> None:
    if absolute_error:
        gradient = np.linspace(0.0, 1.0, width, dtype=np.float32)
        ticks = ((0.0, "0"), (0.5, "0.5"), (1.0, "1"))
    else:
        gradient = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        ticks = ((0.0, "−1"), (0.5, "0"), (1.0, "1"))
    bar = np.repeat(direct.signed_colormap(gradient[None, :]), height, axis=0)
    figure.paste(Image.fromarray(bar, mode="RGB"), (left, top))
    draw.rectangle(
        (left, top, left + width, top + height),
        outline=(30, 30, 30),
        width=1,
    )

    title_font = direct.font(
        direct.FONT_SANS,
        PUBLICATION_FONT_SIZES["colorbar_title"],
    )
    tick_font = direct.font(
        direct.FONT_SANS,
        PUBLICATION_FONT_SIZES["colorbar_tick"],
    )
    draw.text((left, top - 50), title, font=title_font, fill=(0, 0, 0))
    for fraction, label in ticks:
        x_position = left + int(width * fraction)
        draw.line(
            (x_position, top + height, x_position, top + height + 6),
            fill=(0, 0, 0),
            width=1,
        )
        bounds = draw.textbbox((0, 0), label, font=tick_font)
        draw.text(
            (x_position - (bounds[2] - bounds[0]) // 2, top + height + 8),
            label,
            font=tick_font,
            fill=(0, 0, 0),
        )


def draw_publication_colorbar_pair(
    direct,
    draw: ImageDraw.ImageDraw,
    figure: Image.Image,
    bars_left: int,
    bar_top: int,
    bar_width: int,
    bar_gap: int,
) -> None:
    draw_publication_colorbar(
        direct,
        draw,
        figure,
        bars_left,
        bar_top,
        bar_width,
        direct.COLORBAR_H,
        WAVEFIELD_COLORBAR_TITLE,
        absolute_error=False,
    )
    draw_publication_colorbar(
        direct,
        draw,
        figure,
        bars_left + bar_width + bar_gap,
        bar_top,
        bar_width,
        direct.COLORBAR_H,
        ERROR_COLORBAR_TITLE,
        absolute_error=True,
    )


def render_transposed_wavelet_figure(
    cache,
    component: str,
    topography_path: Path,
    output_path: Path,
    vmax: float,
    extent: tuple[float, float, float, float] | None = None,
    panel_width: int = 620,
    panel_height: int = 720,
    source_spec=None,
) -> Path:
    core = load_core_renderer()
    if component not in core.COMPONENTS:
        raise ValueError(f"unknown component {component!r}; expected one of {core.COMPONENTS}")
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    if not cache.results:
        raise ValueError("cannot render an empty model cache")
    validate_approved_frames(tuple(result.frame for result in cache.results))
    for result in cache.results:
        core.validate_frame_result(result)

    direct, extent, topo_panel, base = prepare_map_resources(
        cache,
        topography_path,
        panel_width,
        panel_height,
        extent,
    )
    row_keys = ("raw_lr", "hr", "sr", "absolute_error")
    row_labels = TRANSPOSED_ROW_LABELS
    row_count = len(row_keys)
    column_count = len(cache.results)
    margin_left = 950
    margin_right = 48
    margin_top = 132
    margin_bottom = max(325, min(350, panel_height // 3))
    gap_x = 8
    gap_y = 8
    figure_width = (
        margin_left + column_count * panel_width + (column_count - 1) * gap_x + margin_right
    )
    figure_height = (
        margin_top + row_count * panel_height + (row_count - 1) * gap_y + margin_bottom
    )
    figure = Image.new("RGB", (figure_width, figure_height), (255, 255, 252))
    draw = ImageDraw.Draw(figure)
    title_font = direct.font(
        direct.FONT_SERIF_BOLD,
        PUBLICATION_FONT_SIZES["main_title"],
    )
    heading_font = direct.font(
        direct.FONT_SANS_BOLD,
        PUBLICATION_FONT_SIZES["heading"],
    )
    row_label_font = direct.font(
        direct.FONT_SANS_BOLD,
        PUBLICATION_FONT_SIZES["transposed_row_label"],
    )
    row_label_band_left = 80
    row_label_panel_gap = 60
    row_label_band_right = margin_left - row_label_panel_gap
    row_label_center_x = (row_label_band_left + row_label_band_right) // 2
    title = (
        f"Wavelet-ResShift Reconstruction of the {COMPONENT_DISPLAY[component]} Displacement Response — "
        f"{cache.case_name}"
    )
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((figure_width - (title_bounds[2] - title_bounds[0])) // 2, 12),
        title,
        font=title_font,
        fill=(0, 0, 0),
    )

    normalized_by_frame = []
    column_headings = []
    for column, result in enumerate(cache.results):
        left = margin_left + column * (panel_width + gap_x)
        heading = f"Frame {result.frame} (t = {result.frame * 4} s)"
        column_headings.append(heading)
        bounds = draw.textbbox((0, 0), heading, font=heading_font)
        draw.text(
            (left + (panel_width - (bounds[2] - bounds[0])) // 2, 82),
            heading,
            font=heading_font,
            fill=(0, 0, 0),
        )
        normalized_by_frame.append(
            normalized_frame_panels(
                result,
                component,
                vmax,
                extent,
                panel_width,
                panel_height,
            )
        )

    for row, row_label in enumerate(row_labels):
        top = margin_top + row * (panel_height + gap_y)
        bounds = draw.textbbox((0, 0), row_label, font=row_label_font)
        label_height = bounds[3] - bounds[1]
        draw.text(
            (
                row_label_center_x - (bounds[2] - bounds[0]) // 2,
                top + (panel_height - label_height) // 2 - bounds[1],
            ),
            row_label,
            font=row_label_font,
            fill=(0, 0, 0),
        )
        for column, result in enumerate(cache.results):
            left = margin_left + column * (panel_width + gap_x)
            panel_box = (left, top, panel_width, panel_height)
            draw_mapped_panel(
                direct,
                core,
                figure,
                draw,
                normalized_by_frame[column][row],
                base,
                topo_panel,
                panel_box,
                extent,
                time_s=float(result.frame) * 4.0,
                is_left=(column == 0),
                is_bottom=(row == row_count - 1),
                draw_scale=(row == row_count - 1 and column == 0),
            )

    panel_bottom = margin_top + row_count * panel_height + (row_count - 1) * gap_y
    panel_mid_y = margin_top + (
        row_count * panel_height + (row_count - 1) * gap_y
    ) // 2
    panel_right = (
        margin_left + column_count * panel_width + (column_count - 1) * gap_x
    )
    draw_publication_axis_labels(
        direct,
        draw,
        figure,
        margin_left,
        panel_right,
        panel_bottom,
        panel_mid_y,
    )
    colorbar_gap = 175
    bar_top = panel_bottom + colorbar_gap
    available_width = figure_width - margin_left - margin_right
    bar_width = max(80, (available_width - 80) // 2)
    draw_publication_colorbar_pair(
        direct,
        draw,
        figure,
        margin_left,
        bar_top,
        bar_width,
        80,
    )

    metadata = {
        "model": cache.model_label,
        "case": cache.case_name,
        "component": component,
        "layout": "4_content_rows_by_5_frame_columns",
        "rows": list(row_keys),
        "frames": [result.frame for result in cache.results],
        "times_s": [float(result.frame) * 4.0 for result in cache.results],
        "error": "absolute_sr_minus_hr",
        "title": title,
        "column_headings": column_headings,
        "row_labels": list(row_labels),
        "vmax": float(vmax),
        "extent": list(extent),
        "extent_units": "m",
        "row_label_margin_left_px": margin_left,
        "row_label_font_weight": "bold",
        "row_label_alignment": "centered_in_left_label_band",
        "row_label_band_px": [row_label_band_left, row_label_band_right],
        "row_label_panel_gap_px": row_label_panel_gap,
        "colorbar_gap_px": colorbar_gap,
        "axis_labels": list(AXIS_LABELS),
        "coordinate_system": "Projected coordinates (km)",
        "colorbar_titles": [WAVEFIELD_COLORBAR_TITLE, ERROR_COLORBAR_TITLE],
        "font_sizes_px": dict(PUBLICATION_FONT_SIZES),
        "in_panel_times": False,
        "topography_file": str(Path(topography_path).resolve()),
        "interpolation_smoothing_radius_panel_px": float(
            direct.INTERPOLATION_SMOOTHING_RADIUS
        ),
        "color_convention": "signed red-white-blue fields; positive-half absolute error",
        "lr_rendering": "nearest_native_grid",
        "hr_sr_rendering": "bilinear_display_interpolation",
    }
    if source_spec is not None:
        metadata["source"] = core.cache_provenance(source_spec)
    return write_artifact_pair_atomic(
        figure,
        output_path,
        metadata,
        dpi=(direct.FIGURE_DPI, direct.FIGURE_DPI),
    )


def render_five_model_qualitative_figure(
    caches,
    component: str,
    topography_path: Path,
    output_path: Path,
    vmax: float,
    extent: tuple[float, float, float, float] | None = None,
    panel_width: int = 520,
    panel_height: int = 650,
    source_specs=None,
) -> Path:
    caches = tuple(caches)
    validate_aligned_caches(caches)
    core = load_core_renderer()
    if component not in core.COMPONENTS:
        raise ValueError(f"unknown component {component!r}; expected one of {core.COMPONENTS}")
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    approved_labels = FIVE_MODEL_CACHE_LABELS
    actual_labels = tuple(cache.model_label for cache in caches)
    if actual_labels != approved_labels:
        raise ValueError(f"model order must be {approved_labels}, got {actual_labels}")
    if any(len(cache.results) != 1 for cache in caches):
        raise ValueError("five-model qualitative figure requires exactly one frame per model")

    reference_cache = caches[0]
    reference = reference_cache.results[0]
    direct, extent, topo_panel, base = prepare_map_resources(
        reference_cache,
        topography_path,
        panel_width,
        panel_height,
        extent,
    )
    gap_x = 8
    gap_y = 8
    large_width = 2 * panel_width + gap_y
    large_height = 2 * panel_height + gap_y
    _, large_extent, large_topo_panel, large_base = prepare_map_resources(
        reference_cache,
        topography_path,
        large_width,
        large_height,
        extent,
    )
    margin_left = 175
    margin_right = 48
    margin_top = 132
    margin_bottom = max(325, min(350, panel_height // 3))
    row_label_band = 390
    model_start = margin_left + large_width + row_label_band
    figure_width = (
        model_start
        + len(caches) * panel_width
        + (len(caches) - 1) * gap_x
        + margin_right
    )
    figure_height = margin_top + large_height + margin_bottom
    figure = Image.new("RGB", (figure_width, figure_height), (255, 255, 252))
    draw = ImageDraw.Draw(figure)
    title_font = direct.font(
        direct.FONT_SERIF_BOLD,
        PUBLICATION_FONT_SIZES["main_title"],
    )
    heading_font = direct.font(
        direct.FONT_SANS_BOLD,
        PUBLICATION_FONT_SIZES["heading"],
    )
    row_label_font = direct.font(
        direct.FONT_SANS,
        PUBLICATION_FONT_SIZES["row_label"],
    )
    title = (
        f"{COMPONENT_DISPLAY[component]} Displacement Super-Resolution Comparison — "
        f"{reference_cache.case_name}, t = {reference.frame * 4} s"
    )
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((figure_width - (title_bounds[2] - title_bounds[0])) // 2, 12),
        title,
        font=title_font,
        fill=(0, 0, 0),
    )

    lr_title = NATIVE_LR_HEADING
    lr_bounds = draw.textbbox((0, 0), lr_title, font=heading_font)
    draw.text(
        (margin_left + (large_width - (lr_bounds[2] - lr_bounds[0])) // 2, 82),
        lr_title,
        font=heading_font,
        fill=(0, 0, 0),
    )
    large_lr = normalized_frame_panels(
        reference,
        component,
        vmax,
        large_extent,
        large_width,
        large_height,
    )[0]
    draw_mapped_panel(
        direct,
        core,
        figure,
        draw,
        large_lr,
        large_base,
        large_topo_panel,
        (margin_left, margin_top, large_width, large_height),
        large_extent,
        time_s=float(reference.frame) * 4.0,
        is_left=True,
        is_bottom=True,
        draw_scale=True,
    )

    for row, row_label in enumerate(FIVE_MODEL_ROW_LABELS):
        top = margin_top + row * (panel_height + gap_y)
        bounds = draw.textbbox((0, 0), row_label, font=row_label_font)
        label_height = bounds[3] - bounds[1]
        draw.text(
            (
                model_start - 22 - (bounds[2] - bounds[0]),
                top + (panel_height - label_height) // 2 - bounds[1],
            ),
            row_label,
            font=row_label_font,
            fill=(0, 0, 0),
        )

    for column, cache in enumerate(caches):
        left = model_start + column * (panel_width + gap_x)
        is_ours = cache.model_label == "Wavelet-ResShift (ours)"
        display_label = MODEL_DISPLAY_LABELS[cache.model_label]
        bounds = draw.textbbox((0, 0), display_label, font=heading_font)
        draw.text(
            (left + (panel_width - (bounds[2] - bounds[0])) // 2, 82),
            display_label,
            font=heading_font,
            fill=((190, 0, 0) if is_ours else (0, 0, 0)),
        )
        _, _, sr_norm, error_norm = normalized_frame_panels(
            cache.results[0],
            component,
            vmax,
            extent,
            panel_width,
            panel_height,
        )
        for row, normalized in enumerate((sr_norm, error_norm)):
            top = margin_top + row * (panel_height + gap_y)
            panel_box = (left, top, panel_width, panel_height)
            draw_mapped_panel(
                direct,
                core,
                figure,
                draw,
                normalized,
                base,
                topo_panel,
                panel_box,
                extent,
                time_s=float(reference.frame) * 4.0,
                is_left=False,
                is_bottom=(row == 1),
            )
            if is_ours:
                draw.rectangle(
                    (left, top, left + panel_width, top + panel_height),
                    outline=(190, 0, 0),
                    width=3,
                )

    panel_bottom = margin_top + large_height
    panel_right = (
        model_start + len(caches) * panel_width + (len(caches) - 1) * gap_x
    )
    draw_publication_axis_labels(
        direct,
        draw,
        figure,
        margin_left,
        panel_right,
        panel_bottom,
        margin_top + large_height // 2,
    )
    colorbar_gap = 175
    bar_top = panel_bottom + colorbar_gap
    bars_left = model_start
    bars_width = len(caches) * panel_width + (len(caches) - 1) * gap_x
    bar_width = max(80, (bars_width - 80) // 2)
    draw_publication_colorbar_pair(
        direct,
        draw,
        figure,
        bars_left,
        bar_top,
        bar_width,
        80,
    )

    display_labels = tuple(MODEL_DISPLAY_LABELS[label] for label in actual_labels)
    metadata = {
        "case": reference_cache.case_name,
        "component": component,
        "frame": reference.frame,
        "time_s": float(reference.frame) * 4.0,
        "models": list(display_labels),
        "model_cache_labels": list(actual_labels),
        "layout": "large_raw_lr_plus_5_sr_over_5_absolute_error",
        "error": "absolute_prediction_minus_hr",
        "title": title,
        "native_lr_heading": lr_title,
        "row_labels": list(FIVE_MODEL_ROW_LABELS),
        "error_row_label": FIVE_MODEL_ROW_LABELS[1],
        "vmax": float(vmax),
        "extent": list(extent),
        "extent_units": "m",
        "bicubic_generation": {
            "source": "native_lr",
            "method": "torch.nn.functional.interpolate",
            "mode": "bicubic",
            "align_corners": False,
            "output_shape": [200, 148],
        },
        "left_margin_px": margin_left,
        "row_label_band_px": row_label_band,
        "colorbar_gap_px": colorbar_gap,
        "axis_labels": list(AXIS_LABELS),
        "coordinate_system": "Projected coordinates (km)",
        "colorbar_titles": [WAVEFIELD_COLORBAR_TITLE, ERROR_COLORBAR_TITLE],
        "font_sizes_px": dict(PUBLICATION_FONT_SIZES),
        "in_panel_times": False,
        "topography_file": str(Path(topography_path).resolve()),
        "interpolation_smoothing_radius_panel_px": float(
            direct.INTERPOLATION_SMOOTHING_RADIUS
        ),
        "color_convention": "signed red-white-blue fields; positive-half absolute error",
        "lr_rendering": "nearest_native_grid",
        "prediction_rendering": "bilinear_display_interpolation",
    }
    if source_specs is not None:
        metadata["sources"] = {
            spec.model_label: core.cache_provenance(spec) for spec in source_specs
        }
    return write_artifact_pair_atomic(
        figure,
        output_path,
        metadata,
        dpi=(direct.FIGURE_DPI, direct.FIGURE_DPI),
    )


def render_ten_model_qualitative_figure(
    caches,
    component: str,
    topography_path: Path,
    output_path: Path,
    vmax: float,
    extent: tuple[float, float, float, float] | None = None,
    panel_width: int = 520,
    panel_height: int = 640,
) -> Path:
    """Render native LR, HR reference and ten aligned reconstructions on maps.

    The layout deliberately contains reconstruction fields only.  The complete
    ten-model comparison remains legible at manuscript width, while the
    corresponding numerical errors are reported in the main result table.
    """
    caches = tuple(caches)
    validate_aligned_caches(caches)
    core = load_core_renderer()
    if component not in core.COMPONENTS:
        raise ValueError(f"unknown component {component!r}; expected one of {core.COMPONENTS}")
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    actual_labels = tuple(cache.model_label for cache in caches)
    if actual_labels != TEN_MODEL_CACHE_LABELS:
        raise ValueError(
            f"model order must be {TEN_MODEL_CACHE_LABELS}, got {actual_labels}"
        )
    if any(len(cache.results) != 1 for cache in caches):
        raise ValueError("ten-model qualitative figure requires exactly one frame per model")

    reference_cache = caches[0]
    reference = reference_cache.results[0]
    direct, extent, topo_panel, base = prepare_map_resources(
        reference_cache,
        topography_path,
        panel_width,
        panel_height,
        extent,
    )
    row_count = 3
    column_count = 4
    gap_x = 8
    gap_y = 8
    margin_left = 170
    margin_right = 48
    margin_top = 132
    margin_bottom = 270
    figure_width = (
        margin_left + column_count * panel_width + (column_count - 1) * gap_x + margin_right
    )
    figure_height = (
        margin_top + row_count * panel_height + (row_count - 1) * gap_y + margin_bottom
    )
    figure = Image.new("RGB", (figure_width, figure_height), (255, 255, 252))
    draw = ImageDraw.Draw(figure)
    title_font = direct.font(
        direct.FONT_SERIF_BOLD,
        PUBLICATION_FONT_SIZES["main_title"],
    )
    heading_font = direct.font(
        direct.FONT_SANS_BOLD,
        PUBLICATION_FONT_SIZES["heading"],
    )
    title = (
        f"{COMPONENT_DISPLAY[component]} Displacement Super-Resolution Comparison — "
        f"{reference_cache.case_name}, t = {reference.frame * 4} s"
    )
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((figure_width - (title_bounds[2] - title_bounds[0])) // 2, 12),
        title,
        font=title_font,
        fill=(0, 0, 0),
    )

    context_norms = normalized_frame_panels(
        reference,
        component,
        vmax,
        extent,
        panel_width,
        panel_height,
    )
    panels = [
        (NATIVE_LR_HEADING, context_norms[0], False),
        ("HR Reference (200 × 148)", context_norms[1], False),
    ]
    for cache in caches:
        _, _, prediction_norm, _ = normalized_frame_panels(
            cache.results[0],
            component,
            vmax,
            extent,
            panel_width,
            panel_height,
        )
        panels.append(
            (
                MODEL_DISPLAY_LABELS[cache.model_label],
                prediction_norm,
                cache.model_label == "Wavelet-ResShift (ours)",
            )
        )

    for index, (label, normalized, is_ours) in enumerate(panels):
        row, column = divmod(index, column_count)
        left = margin_left + column * (panel_width + gap_x)
        top = margin_top + row * (panel_height + gap_y)
        label_bounds = draw.textbbox((0, 0), label, font=heading_font)
        draw.text(
            (left + (panel_width - (label_bounds[2] - label_bounds[0])) // 2, top - 42),
            label,
            font=heading_font,
            fill=((190, 0, 0) if is_ours else (0, 0, 0)),
        )
        draw_mapped_panel(
            direct,
            core,
            figure,
            draw,
            normalized,
            base,
            topo_panel,
            (left, top, panel_width, panel_height),
            extent,
            time_s=float(reference.frame) * 4.0,
            is_left=(column == 0),
            is_bottom=(row == row_count - 1),
            draw_scale=(index == 0),
        )
        if is_ours:
            draw.rectangle(
                (left, top, left + panel_width, top + panel_height),
                outline=(190, 0, 0),
                width=3,
            )

    panel_bottom = margin_top + row_count * panel_height + (row_count - 1) * gap_y
    panel_right = margin_left + column_count * panel_width + (column_count - 1) * gap_x
    draw_publication_axis_labels(
        direct,
        draw,
        figure,
        margin_left,
        panel_right,
        panel_bottom,
        margin_top + (row_count * panel_height + (row_count - 1) * gap_y) // 2,
    )
    bar_width = min(900, panel_right - margin_left)
    bar_left = margin_left + (panel_right - margin_left - bar_width) // 2
    draw_publication_colorbar(
        direct,
        draw,
        figure,
        bar_left,
        panel_bottom + 136,
        bar_width,
        direct.COLORBAR_H,
        WAVEFIELD_COLORBAR_TITLE,
        absolute_error=False,
    )

    display_labels = tuple(MODEL_DISPLAY_LABELS[label] for label in actual_labels)
    metadata = {
        "case": reference_cache.case_name,
        "component": component,
        "frame": reference.frame,
        "time_s": float(reference.frame) * 4.0,
        "models": list(display_labels),
        "model_cache_labels": list(actual_labels),
        "layout": "3_rows_by_4_columns__native_lr_hr_reference_10_reconstructions",
        "content": "native_lr_hr_reference_and_reconstructions_only",
        "title": title,
        "vmax": float(vmax),
        "extent": list(extent),
        "extent_units": "m",
        "bicubic_generation": {
            "source": "native_lr",
            "method": "torch.nn.functional.interpolate",
            "mode": "bicubic",
            "align_corners": False,
            "output_shape": [200, 148],
        },
        "axis_labels": list(AXIS_LABELS),
        "coordinate_system": "Projected coordinates (km)",
        "colorbar_titles": [WAVEFIELD_COLORBAR_TITLE],
        "font_sizes_px": dict(PUBLICATION_FONT_SIZES),
        "topography_file": str(Path(topography_path).resolve()),
        "interpolation_smoothing_radius_panel_px": float(
            direct.INTERPOLATION_SMOOTHING_RADIUS
        ),
        "color_convention": "signed red-white-blue fields",
        "lr_rendering": "nearest_native_grid",
        "prediction_rendering": "bilinear_display_interpolation",
    }
    return write_artifact_pair_atomic(
        figure,
        output_path,
        metadata,
        dpi=(direct.FIGURE_DPI, direct.FIGURE_DPI),
    )


def render_ten_model_error_figure(
    caches,
    component: str,
    topography_path: Path,
    output_path: Path,
    vmax: float,
    extent: tuple[float, float, float, float] | None = None,
    panel_width: int = 520,
    panel_height: int = 640,
    error_cap: float | None = None,
    error_cap_percentile: float | None = None,
) -> Path:
    """Render ten aligned normalized absolute-error maps in a 2-by-5 layout."""
    caches = tuple(caches)
    validate_aligned_caches(caches)
    core = load_core_renderer()
    if component not in core.COMPONENTS:
        raise ValueError(f"unknown component {component!r}; expected one of {core.COMPONENTS}")
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    if error_cap is not None and error_cap <= 0:
        raise ValueError("error_cap must be positive when supplied")
    if error_cap_percentile is not None and not 0 < error_cap_percentile <= 100:
        raise ValueError("error_cap_percentile must be in (0, 100]")
    actual_labels = tuple(cache.model_label for cache in caches)
    if actual_labels != TEN_MODEL_CACHE_LABELS:
        raise ValueError(
            f"model order must be {TEN_MODEL_CACHE_LABELS}, got {actual_labels}"
        )
    if any(len(cache.results) != 1 for cache in caches):
        raise ValueError("ten-model error figure requires exactly one frame per model")

    reference_cache = caches[0]
    reference = reference_cache.results[0]
    direct, extent, topo_panel, base = prepare_map_resources(
        reference_cache,
        topography_path,
        panel_width,
        panel_height,
        extent,
    )
    row_count = 2
    column_count = 5
    gap_x = 8
    # Reserve a title-height band between rows so that the second-row model
    # labels remain clearly separated from the first-row images.
    gap_y = 64
    margin_left = 170
    margin_right = 48
    margin_top = 132
    margin_bottom = 270
    figure_width = (
        margin_left + column_count * panel_width + (column_count - 1) * gap_x + margin_right
    )
    figure_height = (
        margin_top + row_count * panel_height + (row_count - 1) * gap_y + margin_bottom
    )
    figure = Image.new("RGB", (figure_width, figure_height), (255, 255, 252))
    draw = ImageDraw.Draw(figure)
    title_font = direct.font(
        direct.FONT_SERIF_BOLD,
        PUBLICATION_FONT_SIZES["main_title"],
    )
    heading_font = direct.font(
        direct.FONT_SANS_BOLD,
        PUBLICATION_FONT_SIZES["heading"],
    )
    title = (
        f"{COMPONENT_DISPLAY[component]} Displacement Reconstruction Absolute Error — "
        f"{reference_cache.case_name}, t = {reference.frame * 4} s"
    )
    display_scale = float(error_cap if error_cap is not None else vmax)
    if error_cap_percentile is not None:
        title += f" (shared P{error_cap_percentile:g} cap)"
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((figure_width - (title_bounds[2] - title_bounds[0])) // 2, 12),
        title,
        font=title_font,
        fill=(0, 0, 0),
    )

    for index, cache in enumerate(caches):
        row, column = divmod(index, column_count)
        left = margin_left + column * (panel_width + gap_x)
        top = margin_top + row * (panel_height + gap_y)
        is_ours = cache.model_label == "Wavelet-ResShift (ours)"
        label = MODEL_DISPLAY_LABELS[cache.model_label]
        label_bounds = draw.textbbox((0, 0), label, font=heading_font)
        draw.text(
            (left + (panel_width - (label_bounds[2] - label_bounds[0])) // 2, top - 48),
            label,
            font=heading_font,
            fill=((190, 0, 0) if is_ours else (0, 0, 0)),
        )
        component_index = core.COMPONENTS.index(component)
        error_values = np.abs(
            cache.results[0].sr[..., component_index]
            - cache.results[0].hr[..., component_index]
        )
        error_norm = direct.resample_regular_grid(
            np.clip(error_values / display_scale, 0.0, 1.0),
            cache.results[0].lon_hr,
            cache.results[0].lat_hr,
            extent,
            panel_width,
            panel_height,
        )
        draw_mapped_panel(
            direct,
            core,
            figure,
            draw,
            error_norm,
            base,
            topo_panel,
            (left, top, panel_width, panel_height),
            extent,
            time_s=float(reference.frame) * 4.0,
            is_left=(column == 0),
            is_bottom=(row == row_count - 1),
            draw_scale=(index == 0),
        )
        if is_ours:
            draw.rectangle(
                (left, top, left + panel_width, top + panel_height),
                outline=(190, 0, 0),
                width=3,
            )

    panel_bottom = margin_top + row_count * panel_height + (row_count - 1) * gap_y
    panel_right = margin_left + column_count * panel_width + (column_count - 1) * gap_x
    draw_publication_axis_labels(
        direct,
        draw,
        figure,
        margin_left,
        panel_right,
        panel_bottom,
        margin_top + (row_count * panel_height + (row_count - 1) * gap_y) // 2,
    )
    bar_width = min(900, panel_right - margin_left)
    bar_left = margin_left + (panel_right - margin_left - bar_width) // 2
    draw_publication_colorbar(
        direct,
        draw,
        figure,
        bar_left,
        panel_bottom + 136,
        bar_width,
        direct.COLORBAR_H,
        (
            ERROR_COLORBAR_TITLE
            if error_cap is None
            else "Normalized absolute displacement error (|u_pred - u_ref| / shared error cap)"
        ),
        absolute_error=True,
    )

    display_labels = tuple(MODEL_DISPLAY_LABELS[label] for label in actual_labels)
    metadata = {
        "case": reference_cache.case_name,
        "component": component,
        "frame": reference.frame,
        "time_s": float(reference.frame) * 4.0,
        "models": list(display_labels),
        "model_cache_labels": list(actual_labels),
        "layout": "2_rows_by_5_columns__10_normalized_absolute_error_maps",
        "error": "absolute_prediction_minus_hr_divided_by_shared_error_scale",
        "reference": "same_frame_hr_reference",
        "title": title,
        "wavefield_vmax": float(vmax),
        "error_scale": float(display_scale),
        "error_scale_normalized_by_wavefield_vmax": float(display_scale / vmax),
        "error_cap_percentile": error_cap_percentile,
        "extent": list(extent),
        "extent_units": "m",
        "axis_labels": list(AXIS_LABELS),
        "coordinate_system": "Projected coordinates (km)",
        "colorbar_titles": [
            (
                ERROR_COLORBAR_TITLE
                if error_cap is None
                else "Normalized absolute displacement error (|u_pred - u_ref| / shared error cap)"
            )
        ],
        "font_sizes_px": dict(PUBLICATION_FONT_SIZES),
        "topography_file": str(Path(topography_path).resolve()),
        "interpolation_smoothing_radius_panel_px": float(
            direct.INTERPOLATION_SMOOTHING_RADIUS
        ),
        "color_convention": "positive-half red-white-blue absolute-error field",
        "prediction_rendering": "bilinear_display_interpolation",
    }
    return write_artifact_pair_atomic(
        figure,
        output_path,
        metadata,
        dpi=(direct.FIGURE_DPI, direct.FIGURE_DPI),
    )


def select_cache_frames(cache, frames: tuple[int, ...]):
    core = load_core_renderer()
    by_frame = {result.frame: result for result in cache.results}
    missing = [frame for frame in frames if frame not in by_frame]
    if missing:
        raise ValueError(f"requested frames are absent from cache: {missing}")
    copied_results = []
    for frame in frames:
        result = by_frame[frame]
        copied = core.FrameResult(
            frame=result.frame,
            lr=result.lr.copy(),
            hr=result.hr.copy(),
            sr=result.sr.copy(),
            lon_lr=result.lon_lr.copy(),
            lat_lr=result.lat_lr.copy(),
            lon_hr=result.lon_hr.copy(),
            lat_hr=result.lat_hr.copy(),
            components=result.components,
        )
        core.validate_frame_result(copied)
        copied_results.append(copied)
    return core.ModelCache(
        model_label=cache.model_label,
        case_name=cache.case_name,
        results=tuple(copied_results),
    )


def reconstruct_full_image_sample(trainer, sample_index: int) -> dict[str, np.ndarray]:
    import torch

    dataset = trainer.test_loader.dataset
    if dataset.patch_size is not None:
        return trainer._reconstruct_full_image(sample_index)

    x = torch.as_tensor(dataset.x[sample_index]).unsqueeze(0).to(trainer.device)
    y = torch.as_tensor(dataset.y[sample_index]).unsqueeze(0).to(trainer.device)
    autocast_enabled = bool(trainer.use_amp and trainer.device.type == "cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=autocast_enabled):
        prediction = trainer.inference(
            x,
            y,
            output_shape=trainer._temporal_output_shape(y),
        )
        prediction = trainer._select_center_temporal_output(
            prediction,
            trainer.temporal_output_window,
        )

    if isinstance(trainer.normalizer, dict):
        hr_normalizer = trainer.normalizer.get("hr")
        lr_normalizer = trainer.normalizer.get("lr")
    else:
        hr_normalizer = trainer.normalizer
        lr_normalizer = trainer.normalizer
    if hr_normalizer is not None:
        prediction = hr_normalizer.decode(prediction)
        y = hr_normalizer.decode(y)
    if lr_normalizer is not None:
        x = lr_normalizer.decode(x)
    return {
        "lr": x[0].detach().cpu().float().numpy(),
        "sr": prediction[0].detach().cpu().float().numpy(),
        "hr": y[0].detach().cpu().float().numpy(),
    }


def unet_requires_legacy_compat(spec) -> bool:
    if spec.slug != "unet":
        return False
    import torch

    payload = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        state = payload.get("model_state_dict", payload.get("state_dict", payload))
    else:
        state = payload
    if not isinstance(state, dict):
        raise ValueError(f"UNet checkpoint does not contain a state dict: {spec.checkpoint}")
    return any("encoder4." in str(key) for key in state)


def reconstruct_labeled_model(spec, case_name: str, frames: tuple[int, ...], device: int):
    core = load_core_renderer()
    helper = core.load_inference_helper()
    import torch

    core.select_cuda_device(torch, device)
    if unet_requires_legacy_compat(spec):
        import models

        compatible_unet = core.load_checkpoint_compatible_unet()
        models.UNet2d = compatible_unet
        models._model_dict["UNet2d"] = compatible_unet
    trainer, _ = helper.build_trainer(spec.run_dir, spec.checkpoint, device)
    dataset = trainer.test_loader.dataset
    if dataset.filenames is None:
        raise RuntimeError(f"test dataset for {spec.model_label} does not expose filenames")
    indices = core.resolve_sample_indices(
        tuple(str(name) for name in dataset.filenames),
        case_name,
        frames,
    )
    components = tuple(str(name) for name in dataset.dyn_vars)
    coordinates = {
        "lon_lr": core.as_numpy(dataset.lon_lr).astype(np.float32, copy=False),
        "lat_lr": core.as_numpy(dataset.lat_lr).astype(np.float32, copy=False),
        "lon_hr": core.as_numpy(dataset.lon_hr).astype(np.float32, copy=False),
        "lat_hr": core.as_numpy(dataset.lat_hr).astype(np.float32, copy=False),
    }
    results = []
    with torch.no_grad():
        for position, (frame, sample_index) in enumerate(
            zip(frames, indices, strict=True),
            start=1,
        ):
            print(
                f"[{spec.slug}] reconstructing {case_name} frame {frame} "
                f"({position}/{len(frames)})",
                flush=True,
            )
            reconstruction = reconstruct_full_image_sample(trainer, sample_index)
            result = core.FrameResult(
                frame=frame,
                lr=np.asarray(reconstruction["lr"], dtype=np.float32),
                hr=np.asarray(reconstruction["hr"], dtype=np.float32),
                sr=np.asarray(reconstruction["sr"], dtype=np.float32),
                components=components,
                **coordinates,
            )
            core.validate_frame_result(result)
            results.append(result)

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return core.ModelCache(
        model_label=spec.model_label,
        case_name=case_name,
        results=tuple(results),
    )


def load_or_reconstruct_cache(
    spec,
    case_name: str,
    frames: tuple[int, ...],
    device: int,
    cache_dir: Path,
    force_reconstruction: bool = False,
):
    core = load_core_renderer()
    frame_token = "-".join(str(frame) for frame in frames)
    cache_path = Path(cache_dir).resolve() / f"{spec.slug}_{case_name}_{frame_token}.npz"
    if cache_path.is_file() and not force_reconstruction:
        try:
            cache = core.load_model_cache(
                cache_path,
                expected_frames=frames,
                expected_spec=spec,
            )
            if cache.model_label != spec.model_label or cache.case_name != case_name:
                raise ValueError(f"cache identity does not match requested model/case: {cache_path}")
            print(f"[{spec.slug}] loading cache: {cache_path}", flush=True)
            return cache
        except (KeyError, ValueError) as error:
            print(f"[{spec.slug}] invalid cache ({error}); reconstructing", flush=True)

    cache = reconstruct_labeled_model(spec, case_name, frames, device)
    core.save_model_cache(
        cache_path,
        cache.model_label,
        cache.case_name,
        cache.results,
        source_spec=spec,
    )
    print(f"[{spec.slug}] saved cache: {cache_path}", flush=True)
    return cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate mapped landscape NZ wavefield qualitative comparisons."
    )
    parser.add_argument("--case", default="S1.HNCZ")
    parser.add_argument("--frames", default="10,20,30,40,50")
    parser.add_argument("--comparison-frame", type=int, default=30)
    parser.add_argument("--component", choices=("Vx", "Vy", "Vz"), default="Vy")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--vmax", type=float, default=5.0e-3)
    parser.add_argument("--topography", type=Path, default=DEFAULT_TOPOGRAPHY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--edm-run",
        type=Path,
        default=Path(APPROVED_RUNS[0][2]),
        help="EDM run directory containing config.yaml and best_model.pth",
    )
    parser.add_argument(
        "--fno-run",
        type=Path,
        default=Path(APPROVED_RUNS[1][2]),
        help="FNO run directory containing config.yaml and best_model.pth",
    )
    parser.add_argument(
        "--unet-run",
        type=Path,
        default=Path(APPROVED_RUNS[2][2]),
        help="U-Net run directory containing config.yaml and best_model.pth",
    )
    parser.add_argument(
        "--wavelet-run",
        type=Path,
        default=Path(APPROVED_RUNS[3][2]),
        help="Wavelet-ResShift run directory containing config.yaml and best_model.pth",
    )
    parser.add_argument("--force-reconstruction", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    core = load_core_renderer()
    frames = core.parse_frames(arguments.frames)
    frames = validate_approved_frames(frames)
    if arguments.comparison_frame not in frames:
        raise ValueError(
            f"comparison frame {arguments.comparison_frame} must be included in --frames {frames}"
        )
    if arguments.vmax <= 0:
        raise ValueError("--vmax must be positive")
    topography_path = arguments.topography.resolve()
    if not topography_path.is_file():
        raise FileNotFoundError(f"topography file does not exist: {topography_path}")
    output_dir = arguments.output_dir.resolve()
    cache_dir = output_dir / "_cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    specs = build_run_specs(
        run_directories={
            "edm": arguments.edm_run,
            "fno": arguments.fno_run,
            "unet": arguments.unet_run,
            "wavelet_resshift": arguments.wavelet_run,
        }
    )
    specs_by_slug = {spec.slug: spec for spec in specs}
    wavelet_spec = specs_by_slug["wavelet_resshift"]
    wavelet_cache = load_or_reconstruct_cache(
        wavelet_spec,
        arguments.case,
        frames,
        arguments.device,
        cache_dir,
        arguments.force_reconstruction,
    )
    comparison_frames = (arguments.comparison_frame,)
    learned_comparison_caches = []
    for slug in ("edm", "fno", "unet"):
        learned_comparison_caches.append(
            load_or_reconstruct_cache(
                specs_by_slug[slug],
                arguments.case,
                comparison_frames,
                arguments.device,
                cache_dir,
                arguments.force_reconstruction,
            )
        )
    wavelet_comparison_cache = select_cache_frames(wavelet_cache, comparison_frames)
    bicubic_cache = build_bicubic_cache(wavelet_comparison_cache)
    comparison_caches = (
        bicubic_cache,
        *learned_comparison_caches,
        wavelet_comparison_cache,
    )
    validate_aligned_caches(comparison_caches)

    frame_token = "-".join(str(frame) for frame in frames)
    qualitative_path = output_dir / (
        f"{arguments.case}_{arguments.component}_frame{arguments.comparison_frame}_"
        "five_model_qualitative_horizontal.png"
    )
    wavelet_path = output_dir / (
        f"{arguments.case}_{arguments.component}_wavelet_resshift_frames{frame_token}_horizontal.png"
    )
    qualitative_metadata = render_five_model_qualitative_figure(
        caches=comparison_caches,
        component=arguments.component,
        topography_path=topography_path,
        output_path=qualitative_path,
        vmax=arguments.vmax,
        source_specs=specs,
    )
    wavelet_metadata = render_transposed_wavelet_figure(
        cache=wavelet_cache,
        component=arguments.component,
        topography_path=topography_path,
        output_path=wavelet_path,
        vmax=arguments.vmax,
        source_spec=wavelet_spec,
    )
    print(f"wrote: {qualitative_path}", flush=True)
    print(f"wrote: {qualitative_metadata}", flush=True)
    print(f"wrote: {wavelet_path}", flush=True)
    print(f"wrote: {wavelet_metadata}", flush=True)


if __name__ == "__main__":
    main()
