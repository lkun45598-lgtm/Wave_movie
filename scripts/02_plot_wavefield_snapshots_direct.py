#!/usr/bin/env python3
"""
Plot signed wavefield snapshots directly from a directory of .dat files.

Expected .dat format
--------------------
Each snapshot file is expected to contain at least three numeric columns:

    x   y   wavefield_value

By default the script reads columns 0, 1 and 2. ``DATA_DIR`` points directly to
the folder containing the ``.dat`` snapshots. Set ``WAVEFIELD_DATA_DIR`` and
``WAVEFIELD_OUTPUT_DIR`` to override the repository-relative defaults.

Optional topography
-------------------
If TOPO_FILE is a valid file, it will be used as a light basemap and for drawing
coastline / isobath contours.  If TOPO_FILE is None or does not exist, the
wavefield will be plotted on a plain white background.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# =============================================================================
# Plot configuration.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directory that directly contains AVS_movie_*.dat files.
DATA_DIR = Path(
    os.environ.get("WAVEFIELD_DATA_DIR", PROJECT_ROOT / "data/raw_wavefield")
)

# Output directory.
OUT_DIR = Path(
    os.environ.get(
        "WAVEFIELD_OUTPUT_DIR",
        PROJECT_ROOT / "outputs/direct_wavefield_snapshots",
    )
)

# Snapshot file name template.  The placeholder {frame:06d} means zero-padded
# frame number, e.g. AVS_movie_000144.dat.
FILENAME_TEMPLATE = "AVS_movie_{frame:06d}.dat"

# Frames to plot.  These are the numbers used in FILENAME_TEMPLATE.
FRAME_INDICES = [10, 20, 30 ,40,50]

# Physical time represented by an increase of one frame index.
# Previous script used time_s = frame_index * 4.
SECONDS_PER_FRAME_INDEX = 4.0

# Optional: explicitly provide the displayed time for each selected frame.
# Use None to compute time from FRAME_INDICES and SECONDS_PER_FRAME_INDEX.
# Example: FRAME_TIMES_SECONDS = [576, 800, 1216, 1600, 2016]
FRAME_TIMES_SECONDS: list[float] | None = None

# Output file stem, without extension.
OUTPUT_STEM = "HATZ_wavefield_snapshots"

# Columns in .dat files.  Python uses 0-based column numbering.
X_COLUMN = 0
Y_COLUMN = 1
VALUE_COLUMN = 2

# Optional topography file with columns: x y elevation_m.
# Set to None when you only want wavefield snapshots without a basemap.
#TOPO_FILE: Path | None = None
TOPO_FILE = PROJECT_ROOT / "assets/topo_coordintaes_NZL_utm.dat"

# Plot extent.  Use None to infer from wavefield coordinates and, if available,
# intersect with topography coverage.  Values are in the same coordinate units
# as the .dat files, normally metres.
EXTENT: tuple[float, float, float, float] | None = None

# Padding applied when EXTENT is inferred automatically.
EXTENT_PADDING_M = 20_000.0

# Color-limit mode:
# - "manual": use MANUAL_VMAX below;
# - "percentile": estimate vmax from the selected frames.
COLOR_LIMIT_MODE = "manual"
MANUAL_VMAX = 5.0e-3
AUTO_VMAX_PERCENTILE = 98.5
AUTO_VMAX_MULTIPLIER = 1.0

# Wavefield transparency and visibility controls.
ALPHA_BASE = 0.10
ALPHA_POWER = 0.35
ALPHA_MAX = 0.92
MIN_VISIBLE_NORM = 0.002

# Remove tiny numerical amplitudes before rasterization.
MIN_ABS_AMPLITUDE = 0
MIN_ABS_NORM = 0.0

# Wavefield rendering mode.
# - "interpolate": recommended for a complete regular coarse grid such as 50 x 40.
#   The signed wavefield is bilinearly interpolated to the plotting raster, then
#   only a very mild display-only Gaussian smoothing is applied.
# - "splat": legacy point-splat renderer, retained as a fallback for irregular
#   or incomplete point sets.
WAVE_RENDER_MODE = "interpolate"

# Mild smoothing applied after regular-grid interpolation, in final panel pixels.
# For a 50 x 40 grid, 0.8-1.5 is normally sufficient.  This affects only the
# rendered image, not the numerical data used for neural-network training.
INTERPOLATION_SMOOTHING_RADIUS = 1.0

# Legacy/fallback point-splat controls.  A 50 x 40 grid requires much larger
# radii than the previous 200 x 148 grid because adjacent nodes are farther apart.
RASTER_SUPERSAMPLE = 4
WAVE_SPLAT_RADIUS = 8.0
WAVE_SMOOTHING_RADIUS = 4.0

# Basemap style when TOPO_FILE is available:
# - "white": very light land/ocean with subtle relief;
# - "relief": muted colored topography/bathymetry.
BASEMAP_STYLE = "white"
WHITE_RELIEF_STRENGTH = 0.045
COASTLINE_COLOR = (28, 28, 28)
ISOBATH_1000_COLOR = (185, 185, 185)
ISOBATH_3000_COLOR = (210, 210, 210)

# Figure layout.
PANEL_W = 560
PANEL_H = 720
GAP_X = 12
MARGIN_L = 122
MARGIN_R = 48
MARGIN_T = 44
MARGIN_B = 170
COLORBAR_H = 20
FIGURE_DPI = 320

# Whether to save a separate image for each frame in addition to the combined
# multi-panel figure.
SAVE_INDIVIDUAL_FRAMES = False

# Font paths for macOS.  The code falls back to PIL's default font if these
# files do not exist on the current machine.
FONT_SERIF = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
FONT_SERIF_BOLD = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
FONT_SERIF_ITALIC = "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf"
FONT_SANS = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_SANS_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


# =============================================================================
# Data structures and I/O
# =============================================================================

@dataclass
class Geometry:
    x: np.ndarray
    y: np.ndarray


@dataclass
class Snapshot:
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray


def font(path: str, size: int) -> ImageFont.ImageFont:
    """Load a TrueType font, with a safe fallback."""
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


def frame_path(frame_index: int) -> Path:
    return DATA_DIR / FILENAME_TEMPLATE.format(frame=frame_index)


def read_snapshot(path: Path) -> Snapshot:
    """Read x, y and wavefield value columns from one .dat file."""
    if not path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {path}")

    data = np.loadtxt(
        path,
        usecols=(X_COLUMN, Y_COLUMN, VALUE_COLUMN),
        dtype=np.float64,
    )

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] != 3:
        raise ValueError(f"Expected three selected columns in {path}, got shape {data.shape}")

    return Snapshot(
        x=data[:, 0].astype(np.float64),
        y=data[:, 1].astype(np.float64),
        values=data[:, 2].astype(np.float32),
    )


def read_geometry_from_first_frame() -> Geometry:
    first = read_snapshot(frame_path(FRAME_INDICES[0]))
    return Geometry(x=first.x, y=first.y)


def read_values(frame_index: int) -> np.ndarray:
    snap = read_snapshot(frame_path(frame_index))
    return snap.values


def read_topography(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a complete regular x-y-z topography grid."""
    topo = np.loadtxt(path, dtype=np.float64)

    if topo.ndim != 2 or topo.shape[1] < 3:
        raise ValueError("Topography file must contain at least three columns: x y z")

    topo = topo[:, :3]
    order = np.lexsort((topo[:, 0], topo[:, 1]))
    topo = topo[order]

    xs = np.unique(topo[:, 0])
    ys = np.unique(topo[:, 1])

    if xs.size * ys.size != topo.shape[0]:
        raise ValueError("Topography is not a complete regular grid.")

    elev = topo[:, 2].reshape(ys.size, xs.size)
    return xs, ys, elev


def maybe_read_topography(path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if path is None:
        return None
    if not path.exists():
        print(f"Warning: TOPO_FILE does not exist, using plain background: {path}")
        return None
    return read_topography(path)


# =============================================================================
# Rasterization and colors
# =============================================================================


def resample_regular_grid(
    values: np.ndarray,
    xs_grid: np.ndarray,
    ys_grid: np.ndarray,
    extent: tuple[float, float, float, float],
    width: int,
    height: int,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = extent
    xs = np.linspace(xmin, xmax, width)
    ys = np.linspace(ymax, ymin, height)

    colf = (xs - xs_grid[0]) / (xs_grid[-1] - xs_grid[0]) * (xs_grid.size - 1)
    rowf = (ys - ys_grid[0]) / (ys_grid[-1] - ys_grid[0]) * (ys_grid.size - 1)

    c0 = np.clip(np.floor(colf).astype(np.int32), 0, xs_grid.size - 2)
    r0 = np.clip(np.floor(rowf).astype(np.int32), 0, ys_grid.size - 2)

    dc = np.clip(colf - c0, 0, 1)
    dr = np.clip(rowf - r0, 0, 1)

    out = np.empty((height, width), dtype=np.float32)

    for j in range(height):
        row0 = values[r0[j], c0] * (1.0 - dc) + values[r0[j], c0 + 1] * dc
        row1 = values[r0[j] + 1, c0] * (1.0 - dc) + values[r0[j] + 1, c0 + 1] * dc
        out[j, :] = row0 * (1.0 - dr[j]) + row1 * dr[j]

    return out


def terrain_rgb(topo: np.ndarray) -> np.ndarray:
    z = topo.astype(np.float32)
    rgb = np.zeros((*z.shape, 3), dtype=np.float32)
    ocean = z < 0
    land = ~ocean

    gy, gx = np.gradient(np.nan_to_num(z, nan=0.0))
    hill = (-0.7 * gx - 0.5 * gy) / (np.hypot(gx, gy) + 1e-6)

    if BASEMAP_STYLE.lower() == "white":
        depth = np.clip((-z[ocean]) / 4200.0, 0, 1)
        ocean_base = np.array([249, 251, 251], dtype=np.float32)
        ocean_tint = np.array([8, 8, 7], dtype=np.float32)
        rgb[ocean] = ocean_base - depth[:, None] * ocean_tint

        elev = np.clip(z[land] / 2600.0, 0, 1)
        land_base = np.array([253, 253, 249], dtype=np.float32)
        land_tint = np.array([5, 5, 4], dtype=np.float32)
        rgb[land] = land_base - elev[:, None] * land_tint

        shade = 1.0 + WHITE_RELIEF_STRENGTH * hill
        rgb *= np.clip(shade, 0.94, 1.04)[..., None]

        return np.clip(rgb, 0, 255).astype(np.uint8)

    zn = np.clip((-z[ocean]) / 3600.0, 0, 1)
    shallow = np.array([230, 235, 231], dtype=np.float32)
    deep = np.array([128, 151, 166], dtype=np.float32)
    rgb[ocean] = shallow * (1 - zn[:, None]) + deep * zn[:, None]

    zl = np.clip(z[land] / 2400.0, 0, 1)
    low = np.array([242, 239, 218], dtype=np.float32)
    high = np.array([116, 132, 110], dtype=np.float32)
    rgb[land] = low * (1 - zl[:, None]) + high * zl[:, None]

    shade = 0.84 + 0.18 * hill
    rgb *= np.clip(shade, 0.72, 1.08)[..., None]

    return np.clip(rgb, 0, 255).astype(np.uint8)


def signed_colormap(norm: np.ndarray) -> np.ndarray:
    """Blue-white-red colormap with white at zero."""
    n = np.clip(norm, -1, 1).astype(np.float32)
    rgb = np.empty((*n.shape, 3), dtype=np.float32)

    neg = n < 0
    pos = ~neg

    tneg = (-n[neg])[:, None]
    tpos = n[pos][:, None]

    white = np.array([250, 248, 240], dtype=np.float32)
    blue = np.array([33, 113, 181], dtype=np.float32)
    deep_blue = np.array([8, 48, 107], dtype=np.float32)
    red = np.array([215, 48, 39], dtype=np.float32)
    deep_red = np.array([103, 0, 31], dtype=np.float32)

    if tneg.size:
        t = tneg**0.35
        mid = white * (1 - t) + blue * t
        rgb[neg] = (
            mid * (1 - np.clip((tneg - 0.7) / 0.3, 0, 1))
            + deep_blue * np.clip((tneg - 0.7) / 0.3, 0, 1)
        )

    if tpos.size:
        t = tpos**0.35
        mid = white * (1 - t) + red * t
        rgb[pos] = (
            mid * (1 - np.clip((tpos - 0.7) / 0.3, 0, 1))
            + deep_red * np.clip((tpos - 0.7) / 0.3, 0, 1)
        )

    return np.clip(rgb, 0, 255).astype(np.uint8)


def rasterize_signed_wave_splat(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    extent: tuple[float, float, float, float],
    width: int,
    height: int,
    vmax: float,
    min_abs_amplitude: float,
    min_abs_norm: float,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = extent

    scale = max(1, int(RASTER_SUPERSAMPLE))
    raster_w = width * scale
    raster_h = height * scale

    px = ((x - xmin) / (xmax - xmin) * (raster_w - 1)).astype(np.int32)
    py = ((ymax - y) / (ymax - ymin) * (raster_h - 1)).astype(np.int32)

    amp_cutoff = max(float(min_abs_amplitude), float(min_abs_norm) * float(vmax))

    mask = (
        (px >= 0)
        & (px < raster_w)
        & (py >= 0)
        & (py < raster_h)
        & np.isfinite(values)
        & (np.abs(values) >= amp_cutoff)
    )

    if not np.any(mask):
        return np.zeros((height, width), dtype=np.float32)

    flat_idx = py[mask] * raster_w + px[mask]
    signed = np.clip(values[mask] / vmax, -1, 1).astype(np.float32)

    pos_flat = np.zeros(raster_w * raster_h, dtype=np.float32)
    neg_flat = np.zeros(raster_w * raster_h, dtype=np.float32)

    np.maximum.at(pos_flat, flat_idx, np.maximum(signed, 0.0))
    np.maximum.at(neg_flat, flat_idx, np.maximum(-signed, 0.0))

    pos_img = Image.fromarray(np.uint8(pos_flat.reshape((raster_h, raster_w)) * 255), mode="L")
    neg_img = Image.fromarray(np.uint8(neg_flat.reshape((raster_h, raster_w)) * 255), mode="L")

    if WAVE_SPLAT_RADIUS > 0:
        splat_px = max(1, int(round(WAVE_SPLAT_RADIUS * scale)))
        splat_size = 2 * splat_px + 1
        pos_img = pos_img.filter(ImageFilter.MaxFilter(splat_size))
        neg_img = neg_img.filter(ImageFilter.MaxFilter(splat_size))

    if WAVE_SMOOTHING_RADIUS > 0:
        blur = WAVE_SMOOTHING_RADIUS * scale
        pos_img = pos_img.filter(ImageFilter.GaussianBlur(blur))
        neg_img = neg_img.filter(ImageFilter.GaussianBlur(blur))

    if scale > 1:
        pos_img = pos_img.resize((width, height), resample=Image.Resampling.LANCZOS)
        neg_img = neg_img.resize((width, height), resample=Image.Resampling.LANCZOS)

    pos = np.asarray(pos_img).astype(np.float32) / 255.0
    neg = np.asarray(neg_img).astype(np.float32) / 255.0

    return np.clip(pos - neg, -1.0, 1.0)


def points_to_complete_regular_grid(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert x-y-value samples to a complete regular grid when possible.

    Returns
    -------
    (xs, ys, grid) or None
        ``grid`` has shape (len(ys), len(xs)) and is ordered with increasing y
        and increasing x.  None is returned for irregular/incomplete point sets.
    """
    finite_xy = np.isfinite(x) & np.isfinite(y)
    if not np.all(finite_xy):
        return None

    xs = np.unique(x)
    ys = np.unique(y)

    if xs.size < 2 or ys.size < 2:
        return None
    if xs.size * ys.size != x.size:
        return None

    ix = np.searchsorted(xs, x)
    iy = np.searchsorted(ys, y)

    if np.any(ix < 0) or np.any(ix >= xs.size):
        return None
    if np.any(iy < 0) or np.any(iy >= ys.size):
        return None

    # Reject duplicated or missing x-y pairs.
    linear = iy * xs.size + ix
    if np.unique(linear).size != x.size:
        return None

    grid = np.full((ys.size, xs.size), np.nan, dtype=np.float32)
    grid[iy, ix] = values.astype(np.float32, copy=False)

    if np.any(~np.isfinite(grid)):
        return None

    return xs.astype(np.float64), ys.astype(np.float64), grid


def smooth_signed_norm(norm: np.ndarray, radius: float) -> np.ndarray:
    """Apply display-only Gaussian smoothing without mixing signs prematurely."""
    if radius <= 0:
        return np.clip(norm, -1.0, 1.0).astype(np.float32, copy=False)

    pos_img = Image.fromarray(
        np.uint8(np.clip(norm, 0.0, 1.0) * 255.0),
        mode="L",
    )
    neg_img = Image.fromarray(
        np.uint8(np.clip(-norm, 0.0, 1.0) * 255.0),
        mode="L",
    )

    pos_img = pos_img.filter(ImageFilter.GaussianBlur(float(radius)))
    neg_img = neg_img.filter(ImageFilter.GaussianBlur(float(radius)))

    pos = np.asarray(pos_img, dtype=np.float32) / 255.0
    neg = np.asarray(neg_img, dtype=np.float32) / 255.0
    return np.clip(pos - neg, -1.0, 1.0)


def rasterize_signed_wave_interpolated(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    extent: tuple[float, float, float, float],
    width: int,
    height: int,
    vmax: float,
    min_abs_amplitude: float,
    min_abs_norm: float,
) -> np.ndarray | None:
    """Render a complete regular coarse grid by bilinear interpolation.

    This is preferable to enlarging every coarse node into a colored dot.  The
    interpolation only changes how the snapshot is displayed; it does not add
    spatial information beyond the original grid.
    """
    regular = points_to_complete_regular_grid(x, y, values)
    if regular is None:
        return None

    xs_grid, ys_grid, value_grid = regular

    amp_cutoff = max(float(min_abs_amplitude), float(min_abs_norm) * float(vmax))
    clean = value_grid.copy()
    clean[np.abs(clean) < amp_cutoff] = 0.0

    norm_grid = np.clip(clean / float(vmax), -1.0, 1.0).astype(np.float32)
    norm_panel = resample_regular_grid(
        norm_grid,
        xs_grid,
        ys_grid,
        extent,
        width,
        height,
    )

    return smooth_signed_norm(norm_panel, INTERPOLATION_SMOOTHING_RADIUS)


def rasterize_signed_wave(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    extent: tuple[float, float, float, float],
    width: int,
    height: int,
    vmax: float,
    min_abs_amplitude: float,
    min_abs_norm: float,
) -> np.ndarray:
    """Render the signed wavefield using the selected rendering strategy."""
    mode = WAVE_RENDER_MODE.lower().strip()

    if mode == "interpolate":
        interpolated = rasterize_signed_wave_interpolated(
            x,
            y,
            values,
            extent,
            width,
            height,
            vmax,
            min_abs_amplitude,
            min_abs_norm,
        )
        if interpolated is not None:
            return interpolated

        print(
            "Warning: wavefield coordinates are not a complete regular grid; "
            "falling back to point-splat rendering."
        )

    return rasterize_signed_wave_splat(
        x,
        y,
        values,
        extent,
        width,
        height,
        vmax,
        min_abs_amplitude,
        min_abs_norm,
    )


def alpha_blend(base: np.ndarray, overlay: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None], 0, 1)
    return np.clip(
        base.astype(np.float32) * (1 - a) + overlay.astype(np.float32) * a,
        0,
        255,
    ).astype(np.uint8)


# =============================================================================
# Drawing helpers
# =============================================================================


def draw_contour_level(
    draw: ImageDraw.ImageDraw,
    topo: np.ndarray,
    box: tuple[int, int, int, int],
    level: float,
    color: tuple[int, int, int],
    width: int,
    stride: int = 3,
) -> None:
    left, top, w, h = box
    edges = ((0, 1), (1, 2), (2, 3), (3, 0))

    def interp(p0, p1, v0, v1):
        t = 0.5 if abs(v1 - v0) < 1e-12 else (level - v0) / (v1 - v0)
        return p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])

    for j in range(0, h - stride, stride):
        for i in range(0, w - stride, stride):
            vals = [
                float(topo[j, i]),
                float(topo[j, i + stride]),
                float(topo[j + stride, i + stride]),
                float(topo[j + stride, i]),
            ]

            if min(vals) > level or max(vals) < level:
                continue

            pts = [
                (left + i, top + j),
                (left + i + stride, top + j),
                (left + i + stride, top + j + stride),
                (left + i, top + j + stride),
            ]

            crossings = []

            for a, b in edges:
                va, vb = vals[a], vals[b]
                if va == vb:
                    continue
                if (va <= level <= vb) or (vb <= level <= va):
                    crossings.append(interp(pts[a], pts[b], va, vb))

            if len(crossings) == 2:
                draw.line((crossings[0], crossings[1]), fill=color, width=width)
            elif len(crossings) == 4:
                draw.line((crossings[0], crossings[1]), fill=color, width=width)
                draw.line((crossings[2], crossings[3]), fill=color, width=width)


def nice_ticks(vmin: float, vmax: float, step: float) -> list[float]:
    first = math.ceil(vmin / step) * step
    ticks = []
    val = first

    while val <= vmax + 1e-9:
        ticks.append(val)
        val += step

    return ticks


def format_time_text(time_s: float) -> str:
    if abs(time_s - round(time_s)) < 1e-9:
        return f"t = {int(round(time_s))} s"
    return f"t = {time_s:.2f} s"


def draw_panel_frame(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    extent: tuple[float, float, float, float],
    label: str,
    time_s: float,
    is_left: bool,
    is_bottom: bool,
    show_time: bool = True,
    tick_font_size: int = 17,
) -> None:
    left, top, w, h = box
    xmin, xmax, ymin, ymax = extent

    draw.rectangle((left, top, left + w, top + h), outline=(28, 28, 28), width=2)

    f_label = font(FONT_SERIF_BOLD, 34)
    f_time = font(FONT_SERIF_ITALIC, 24)
    f_tick = font(FONT_SANS, tick_font_size)

    if label:
        draw.text((left + 12, top + 10), label, font=f_label, fill=(0, 0, 0))

    if show_time:
        time_text = format_time_text(time_s)
        tw = draw.textbbox((0, 0), time_text, font=f_time)[2]
        draw.text(
            (left + w - tw - 14, top + 14),
            time_text,
            font=f_time,
            fill=(0, 0, 0),
        )

    for xk in nice_ticks(xmin / 1000.0, xmax / 1000.0, 200.0):
        x = left + int(round((xk * 1000.0 - xmin) / (xmax - xmin) * w))
        draw.line((x, top + h, x, top + h + 7), fill=(0, 0, 0), width=1)

        if is_bottom:
            s = f"{int(xk)}"
            bb = draw.textbbox((0, 0), s, font=f_tick)
            draw.text((x - (bb[2] - bb[0]) // 2, top + h + 9), s, font=f_tick, fill=(0, 0, 0))

    for yk in nice_ticks(ymin / 1000.0, ymax / 1000.0, 200.0):
        ypix = top + int(round((ymax - yk * 1000.0) / (ymax - ymin) * h))
        draw.line((left - 7, ypix, left, ypix), fill=(0, 0, 0), width=1)

        if is_left:
            s = f"{int(yk)}"
            bb = draw.textbbox((0, 0), s, font=f_tick)
            draw.text((left - (bb[2] - bb[0]) - 10, ypix - 9), s, font=f_tick, fill=(0, 0, 0))


def draw_scale_bar(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    extent: tuple[float, float, float, float],
    font_size: int = 17,
) -> None:
    left, top, w, h = box
    bar_km = 200
    bar_px = int(bar_km * 1000.0 / (extent[1] - extent[0]) * w)

    x0 = left + 24
    y0 = top + h - 56

    draw.line((x0, y0, x0 + bar_px, y0), fill=(0, 0, 0), width=4)
    draw.line((x0, y0 - 7, x0, y0 + 7), fill=(0, 0, 0), width=2)
    draw.line((x0 + bar_px, y0 - 7, x0 + bar_px, y0 + 7), fill=(0, 0, 0), width=2)
    draw.text(
        (x0, y0 + 10),
        "200 km",
        font=font(FONT_SANS, font_size),
        fill=(0, 0, 0),
    )


def draw_axis_labels(
    draw: ImageDraw.ImageDraw,
    fig: Image.Image,
    fig_w: int,
    panel_bottom: int,
    panel_mid_y: int,
) -> None:
    draw.text(
        (fig_w // 2 - 120, panel_bottom + 42),
        "Local UTM x (km)",
        font=font(FONT_SANS, 24),
        fill=(0, 0, 0),
    )

    y_label = Image.new("RGBA", (360, 36), (255, 255, 255, 0))
    yd = ImageDraw.Draw(y_label)
    yd.text((0, 0), "Local UTM y (km)", font=font(FONT_SANS, 24), fill=(0, 0, 0))
    y_label = y_label.rotate(90, expand=True)

    fig.paste(y_label.convert("RGB"), (14, panel_mid_y - y_label.height // 2))


def draw_colorbar(
    draw: ImageDraw.ImageDraw,
    fig: Image.Image,
    cb_left: int,
    cb_top: int,
    cb_w: int,
    cb_h: int,
) -> None:
    grad = np.linspace(-1, 1, cb_w, dtype=np.float32)[None, :]
    cb = np.repeat(signed_colormap(grad), cb_h, axis=0)

    fig.paste(Image.fromarray(cb, mode="RGB"), (cb_left, cb_top))

    draw.rectangle(
        (cb_left, cb_top, cb_left + cb_w, cb_top + cb_h),
        outline=(30, 30, 30),
        width=1,
    )

    draw.text(
        (cb_left, cb_top - 30),
        "Clipped wavefield value / vmax",
        font=font(FONT_SANS, 20),
        fill=(0, 0, 0),
    )

    for frac, lab in [(0, "-1"), (0.5, "0"), (1, "1")]:
        x = cb_left + int(cb_w * frac)
        draw.line((x, cb_top + cb_h, x, cb_top + cb_h + 6), fill=(0, 0, 0), width=1)
        bb = draw.textbbox((0, 0), lab, font=font(FONT_SANS, 17))
        draw.text((x - (bb[2] - bb[0]) // 2, cb_top + cb_h + 8), lab, font=font(FONT_SANS, 17), fill=(0, 0, 0))


# =============================================================================
# Main workflow
# =============================================================================


def validate_settings() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {DATA_DIR}")

    if not FRAME_INDICES:
        raise ValueError("FRAME_INDICES is empty.")

    if FRAME_TIMES_SECONDS is not None and len(FRAME_TIMES_SECONDS) != len(FRAME_INDICES):
        raise ValueError("FRAME_TIMES_SECONDS must have the same length as FRAME_INDICES.")

    if COLOR_LIMIT_MODE not in {"manual", "percentile"}:
        raise ValueError("COLOR_LIMIT_MODE must be 'manual' or 'percentile'.")

    if WAVE_RENDER_MODE.lower().strip() not in {"interpolate", "splat"}:
        raise ValueError("WAVE_RENDER_MODE must be 'interpolate' or 'splat'.")

    if INTERPOLATION_SMOOTHING_RADIUS < 0:
        raise ValueError("INTERPOLATION_SMOOTHING_RADIUS must be non-negative.")

    for idx in FRAME_INDICES:
        path = frame_path(idx)
        if not path.exists():
            raise FileNotFoundError(f"Missing frame {idx}: {path}")


def auto_vmax() -> float:
    vals = []

    for idx in FRAME_INDICES:
        arr = read_values(idx)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        vals.append(float(np.percentile(np.abs(finite), AUTO_VMAX_PERCENTILE)))

    if not vals:
        raise ValueError("No finite wavefield values found for automatic vmax estimation.")

    vmax = float(np.median(vals) * AUTO_VMAX_MULTIPLIER)
    if vmax <= 0:
        raise ValueError("Automatic vmax is non-positive. Check input wavefield values.")

    return vmax


def color_vmax() -> float:
    if COLOR_LIMIT_MODE == "manual":
        if MANUAL_VMAX <= 0:
            raise ValueError("MANUAL_VMAX must be positive.")
        return float(MANUAL_VMAX)

    return auto_vmax()


def compute_frame_times() -> list[float]:
    if FRAME_TIMES_SECONDS is not None:
        return [float(t) for t in FRAME_TIMES_SECONDS]
    return [float(idx) * float(SECONDS_PER_FRAME_INDEX) for idx in FRAME_INDICES]


def compute_extent(
    geom: Geometry,
    topo: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[float, float, float, float]:
    if EXTENT is not None:
        return tuple(float(v) for v in EXTENT)

    xmin = float(np.nanmin(geom.x)) + EXTENT_PADDING_M
    xmax = float(np.nanmax(geom.x)) - EXTENT_PADDING_M
    ymin = float(np.nanmin(geom.y)) + EXTENT_PADDING_M
    ymax = float(np.nanmax(geom.y)) - EXTENT_PADDING_M

    if topo is not None:
        topo_x, topo_y, _ = topo
        xmin = max(xmin, float(topo_x.min()) + EXTENT_PADDING_M)
        xmax = min(xmax, float(topo_x.max()) - EXTENT_PADDING_M)
        ymin = max(ymin, float(topo_y.min()) + EXTENT_PADDING_M)
        ymax = min(ymax, float(topo_y.max()) - EXTENT_PADDING_M)

    if xmin >= xmax or ymin >= ymax:
        raise ValueError(
            "Invalid inferred extent. Set EXTENT manually or reduce EXTENT_PADDING_M. "
            f"Current inferred values: {(xmin, xmax, ymin, ymax)}"
        )

    return (xmin, xmax, ymin, ymax)


def build_base_panel(
    topo: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    extent: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray | None]:
    if topo is None:
        base = np.full((PANEL_H, PANEL_W, 3), 255, dtype=np.uint8)
        return base, None

    topo_x, topo_y, topo_z = topo
    topo_panel = resample_regular_grid(topo_z, topo_x, topo_y, extent, PANEL_W, PANEL_H)
    base = terrain_rgb(topo_panel)
    return base, topo_panel


def render_one_panel(
    frame_index: int,
    time_s: float,
    geom: Geometry,
    extent: tuple[float, float, float, float],
    base: np.ndarray,
    topo_panel: np.ndarray | None,
    vmax: float,
    label: str = "",
) -> Image.Image:
    values = read_values(frame_index)

    if values.shape[0] != geom.x.shape[0]:
        raise ValueError(
            f"Frame {frame_index} has {values.shape[0]} values, "
            f"but first frame geometry has {geom.x.shape[0]} nodes."
        )

    norm = rasterize_signed_wave(
        geom.x,
        geom.y,
        values,
        extent,
        PANEL_W,
        PANEL_H,
        vmax,
        MIN_ABS_AMPLITUDE,
        MIN_ABS_NORM,
    )

    overlay = signed_colormap(norm)
    alpha = np.clip(
        ALPHA_BASE + (ALPHA_MAX - ALPHA_BASE) * np.abs(norm) ** ALPHA_POWER,
        0,
        ALPHA_MAX,
    )
    alpha[np.abs(norm) < MIN_VISIBLE_NORM] = 0.0

    panel_rgb = alpha_blend(base, overlay, alpha)
    panel = Image.fromarray(panel_rgb, mode="RGB")
    draw = ImageDraw.Draw(panel)

    panel_box = (0, 0, PANEL_W, PANEL_H)

    if topo_panel is not None:
        draw_contour_level(draw, topo_panel, panel_box, -3000.0, ISOBATH_3000_COLOR, 1, stride=5)
        draw_contour_level(draw, topo_panel, panel_box, -1000.0, ISOBATH_1000_COLOR, 1, stride=5)
        draw_contour_level(draw, topo_panel, panel_box, 0.0, COASTLINE_COLOR, 2, stride=3)

    draw_panel_frame(
        draw,
        panel_box,
        extent,
        label=label,
        time_s=time_s,
        is_left=True,
        is_bottom=True,
    )
    draw_scale_bar(draw, panel_box, extent)

    return panel


def save_individual_frames(
    geom: Geometry,
    extent: tuple[float, float, float, float],
    base: np.ndarray,
    topo_panel: np.ndarray | None,
    vmax: float,
    frame_times: list[float],
) -> None:
    individual_dir = OUT_DIR / f"{OUTPUT_STEM}_frames"
    individual_dir.mkdir(parents=True, exist_ok=True)

    for idx, time_s in zip(FRAME_INDICES, frame_times, strict=True):
        panel = render_one_panel(idx, time_s, geom, extent, base, topo_panel, vmax)
        out = individual_dir / f"{OUTPUT_STEM}_{idx:06d}.png"
        panel.save(out, dpi=(FIGURE_DPI, FIGURE_DPI))
        print(f"Wrote {out}")


def render_combined_figure(
    geom: Geometry,
    extent: tuple[float, float, float, float],
    base: np.ndarray,
    topo_panel: np.ndarray | None,
    vmax: float,
    frame_times: list[float],
) -> Image.Image:
    n_cols = len(FRAME_INDICES)

    fig_w = MARGIN_L + n_cols * PANEL_W + (n_cols - 1) * GAP_X + MARGIN_R
    fig_h = MARGIN_T + PANEL_H + MARGIN_B

    fig = Image.new("RGB", (fig_w, fig_h), (255, 255, 252))
    draw = ImageDraw.Draw(fig)

    labels = [f"({chr(ord('a') + i)})" for i in range(n_cols)]

    for col, (idx, time_s) in enumerate(zip(FRAME_INDICES, frame_times, strict=True)):
        left = MARGIN_L + col * (PANEL_W + GAP_X)
        top = MARGIN_T

        values = read_values(idx)
        if values.shape[0] != geom.x.shape[0]:
            raise ValueError(
                f"Frame {idx} has {values.shape[0]} values, "
                f"but first frame geometry has {geom.x.shape[0]} nodes."
            )

        norm = rasterize_signed_wave(
            geom.x,
            geom.y,
            values,
            extent,
            PANEL_W,
            PANEL_H,
            vmax,
            MIN_ABS_AMPLITUDE,
            MIN_ABS_NORM,
        )

        overlay = signed_colormap(norm)
        alpha = np.clip(
            ALPHA_BASE + (ALPHA_MAX - ALPHA_BASE) * np.abs(norm) ** ALPHA_POWER,
            0,
            ALPHA_MAX,
        )
        alpha[np.abs(norm) < MIN_VISIBLE_NORM] = 0.0

        panel_rgb = alpha_blend(base, overlay, alpha)
        fig.paste(Image.fromarray(panel_rgb, mode="RGB"), (left, top))

        panel_box = (left, top, PANEL_W, PANEL_H)

        if topo_panel is not None:
            draw_contour_level(draw, topo_panel, panel_box, -3000.0, ISOBATH_3000_COLOR, 1, stride=5)
            draw_contour_level(draw, topo_panel, panel_box, -1000.0, ISOBATH_1000_COLOR, 1, stride=5)
            draw_contour_level(draw, topo_panel, panel_box, 0.0, COASTLINE_COLOR, 2, stride=3)

        draw_panel_frame(
            draw,
            panel_box,
            extent,
            label=labels[col],
            time_s=time_s,
            is_left=(col == 0),
            is_bottom=True,
        )

        if col == 0:
            draw_scale_bar(draw, panel_box, extent)

    panel_bottom = MARGIN_T + PANEL_H
    panel_mid_y = MARGIN_T + PANEL_H // 2

    draw_axis_labels(draw, fig, fig_w, panel_bottom, panel_mid_y)
    draw_colorbar(draw, fig, fig_w // 2 - 330, panel_bottom + 92, 660, COLORBAR_H)

    return fig


def write_metadata(
    extent: tuple[float, float, float, float],
    vmax: float,
    frame_times: list[float],
    topo_used: bool,
) -> Path:
    meta = OUT_DIR / f"{OUTPUT_STEM}_metadata.txt"

    meta.write_text(
        "\n".join(
            [
                "Direct wavefield snapshot plotting metadata",
                f"data_dir: {DATA_DIR}",
                f"filename_template: {FILENAME_TEMPLATE}",
                f"frames: {FRAME_INDICES}",
                f"times_s: {frame_times}",
                f"seconds_per_frame_index: {SECONDS_PER_FRAME_INDEX}",
                f"value_column: {VALUE_COLUMN}",
                f"extent_local_utm_m: {extent}",
                f"color_limit_mode: {COLOR_LIMIT_MODE}",
                f"vmax: {vmax}",
                f"auto_vmax_percentile: {AUTO_VMAX_PERCENTILE}",
                f"auto_vmax_multiplier: {AUTO_VMAX_MULTIPLIER}",
                f"topography_used: {topo_used}",
                f"topography_file: {TOPO_FILE}",
                f"basemap_style: {BASEMAP_STYLE}",
                f"white_relief_strength: {WHITE_RELIEF_STRENGTH}",
                f"wave_render_mode: {WAVE_RENDER_MODE}",
                f"interpolation_smoothing_radius_panel_px: {INTERPOLATION_SMOOTHING_RADIUS}",
                f"raster_supersample: {RASTER_SUPERSAMPLE}",
                f"wave_splat_radius_panel_px: {WAVE_SPLAT_RADIUS}",
                f"wave_smoothing_radius_panel_px: {WAVE_SMOOTHING_RADIUS}",
                f"min_abs_amplitude: {MIN_ABS_AMPLITUDE}",
                f"min_abs_norm: {MIN_ABS_NORM}",
                (
                    "overlay_alpha: "
                    f"base={ALPHA_BASE}, "
                    f"power={ALPHA_POWER}, "
                    f"max={ALPHA_MAX}, "
                    f"min_visible_norm={MIN_VISIBLE_NORM}"
                ),
                "color convention: red = positive value, blue = negative value, white = zero",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return meta


def main() -> None:
    validate_settings()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    geom = read_geometry_from_first_frame()
    topo = maybe_read_topography(TOPO_FILE)
    extent = compute_extent(geom, topo)
    base, topo_panel = build_base_panel(topo, extent)
    vmax = color_vmax()
    frame_times = compute_frame_times()

    fig = render_combined_figure(geom, extent, base, topo_panel, vmax, frame_times)

    png = OUT_DIR / f"{OUTPUT_STEM}.png"
    pdf = OUT_DIR / f"{OUTPUT_STEM}.pdf"

    fig.save(png, dpi=(FIGURE_DPI, FIGURE_DPI))
    fig.save(pdf, resolution=float(FIGURE_DPI))

    if SAVE_INDIVIDUAL_FRAMES:
        save_individual_frames(geom, extent, base, topo_panel, vmax, frame_times)

    meta = write_metadata(extent, vmax, frame_times, topo_used=(topo is not None))

    print(f"Wrote {png}")
    print(f"Wrote {pdf}")
    print(f"Wrote {meta}")


if __name__ == "__main__":
    main()
