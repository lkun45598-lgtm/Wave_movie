from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
MASKED_SCRIPT_DIR = SCRIPT_DIR / "ocean-SR-training-masked"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_visualize_bohai_xyz_sparsemask import (  # noqa: E402
    COMPONENTS,
    INTERP_COMPONENTS,
    SPARSE_COMPONENTS,
    compute_metrics,
    load_coordinate_extent,
    load_field,
    load_mask,
    load_stack,
    load_xyz_prediction,
    robust_pos_limit,
    robust_sym_limit,
    sort_key_from_base,
)


DEFAULT_DATASET_ROOT = Path("/data/Bohai_Sea/process_data_sparsemask_2x")
DEFAULT_PREDICTION_DIR = Path(
    "/data1/user/lz/wave_movie/testouts/"
    "Resshift_SparseMask2xObserved_XYZ_MSEAux_BS32_200ep/predictions"
)
DEFAULT_OUT_DIR = Path(
    "/data1/user/lz/wave_movie/testouts/"
    "Resshift_SparseMask2xObserved_XYZ_MSEAux_BS32_200ep/paper_results_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create paper-style result figures/tables for Bohai XYZ sparse reconstruction."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--case", default="S1_TTTZ")
    parser.add_argument("--frame", type=int, default=50)
    parser.add_argument("--trace-start", type=int, default=1)
    parser.add_argument("--trace-end", type=int, default=100)
    parser.add_argument("--component", choices=COMPONENTS, default="Vz")
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def base_name(case: str, frame: int) -> str:
    return f"{case}_{frame:06d}"


def resolve_prediction_map(prediction_dir: Path) -> dict[str, Path]:
    paths = sorted(prediction_dir.glob("*_sr.npy"), key=lambda p: sort_key_from_base(p.stem.removesuffix("_sr")))
    if not paths:
        raise FileNotFoundError(f"No *_sr.npy predictions found in {prediction_dir}")
    return {path.stem.removesuffix("_sr"): path for path in paths}


def load_frame_bundle(dataset_root: Path, prediction_map: dict[str, Path], base: str) -> dict[str, np.ndarray]:
    if base not in prediction_map:
        raise FileNotFoundError(f"Missing prediction for {base}")
    return {
        "hr": load_stack(dataset_root, "hr", COMPONENTS, base),
        "sparse": load_stack(dataset_root, "lr", SPARSE_COMPONENTS, base),
        "interp": load_stack(dataset_root, "lr", INTERP_COMPONENTS, base),
        "pred": load_xyz_prediction(prediction_map[base]),
        "mask": load_mask(dataset_root, base),
    }


def savefig(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def add_image(
    fig: plt.Figure,
    ax: plt.Axes,
    data: np.ndarray,
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    extent: list[float],
    title: str,
    show_ylabel: bool,
    show_xlabel: bool,
    xlabel: str,
    ylabel: str,
) -> matplotlib.image.AxesImage:
    image = ax.imshow(
        data,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=11, pad=5)
    ax.set_xlabel(xlabel if show_xlabel else "", fontsize=9)
    ax.set_ylabel(ylabel if show_ylabel else "", fontsize=9)
    if not show_ylabel:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal", adjustable="box")
    return image


def plot_main_qualitative(
    bundle: dict[str, np.ndarray],
    base: str,
    extent: list[float],
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    dpi: int,
) -> Path:
    hr = bundle["hr"]
    sparse = bundle["sparse"]
    interp = bundle["interp"]
    pred = bundle["pred"]

    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, component in enumerate(COMPONENTS):
        rows.append((component, sparse[..., idx], interp[..., idx], pred[..., idx], hr[..., idx]))
    rows.append((
        "|V|",
        np.linalg.norm(sparse, axis=-1),
        np.linalg.norm(interp, axis=-1),
        np.linalg.norm(pred, axis=-1),
        np.linalg.norm(hr, axis=-1),
    ))

    fig = plt.figure(figsize=(18.0, 10.5), constrained_layout=False)
    gs = fig.add_gridspec(
        len(rows),
        8,
        width_ratios=[1, 1, 1, 1, 0.04, 1, 1, 0.04],
        left=0.035,
        right=0.985,
        bottom=0.055,
        top=0.925,
        wspace=0.07,
        hspace=0.22,
    )
    fig.suptitle(
        f"Main qualitative comparison on {base}: sparse reconstruction of three-component wavefield",
        fontsize=14,
        y=0.985,
    )

    col_titles = [
        "Sparse observation\n25% regular grid",
        "Linear interpolation\nbaseline",
        "XYZ-joint ResShift\nreconstruction",
        "Full-field reference\nHR target",
        "",
        "Interpolation error\n|Interp-HR|",
        "ResShift error\n|SR-HR|",
        "",
    ]
    for row_idx, (name, sparse_arr, interp_arr, pred_arr, hr_arr) in enumerate(rows):
        field_cmap = "Reds" if name == "|V|" else "seismic"
        if name == "|V|":
            field_vmin = 0.0
            field_vmax = robust_pos_limit([sparse_arr, interp_arr, pred_arr, hr_arr], percentile=99.5)
        else:
            field_lim = robust_sym_limit([interp_arr, pred_arr, hr_arr], percentile=99.5)
            field_vmin = -field_lim
            field_vmax = field_lim
        interp_err = np.abs(interp_arr - hr_arr)
        pred_err = np.abs(pred_arr - hr_arr)
        err_vmax = robust_pos_limit([interp_err, pred_err], percentile=99.0)

        images = [sparse_arr, interp_arr, pred_arr, hr_arr]
        field_im = None
        for col_idx, data in enumerate(images):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            title = col_titles[col_idx] if row_idx == 0 else ""
            if col_idx == 0:
                title = f"{name}\n{title}" if title else name
            field_im = add_image(
                fig,
                ax,
                data,
                cmap=field_cmap,
                vmin=field_vmin,
                vmax=field_vmax,
                extent=extent,
                title=title,
                show_ylabel=(col_idx == 0),
                show_xlabel=(row_idx == len(rows) - 1),
                xlabel=xlabel,
                ylabel=ylabel,
            )
        cax = fig.add_subplot(gs[row_idx, 4])
        cbar = fig.colorbar(field_im, cax=cax)
        cbar.ax.tick_params(labelsize=7)
        cbar.ax.set_title("value", fontsize=8, pad=4)

        err_im = None
        for err_col, data in zip([5, 6], [interp_err, pred_err]):
            ax = fig.add_subplot(gs[row_idx, err_col])
            err_im = add_image(
                fig,
                ax,
                data,
                cmap="magma",
                vmin=0.0,
                vmax=err_vmax,
                extent=extent,
                title=col_titles[err_col] if row_idx == 0 else "",
                show_ylabel=False,
                show_xlabel=(row_idx == len(rows) - 1),
                xlabel=xlabel,
                ylabel=ylabel,
            )
        cax = fig.add_subplot(gs[row_idx, 7])
        cbar = fig.colorbar(err_im, cax=cax)
        cbar.ax.tick_params(labelsize=7)
        cbar.ax.set_title("abs. err.", fontsize=8, pad=4)

    out_path = out_dir / "figures" / f"fig_main_qualitative_{base}.png"
    savefig(fig, out_path, dpi)
    return out_path


def choose_zoom_box(hr_component: np.ndarray, box_size: int = 52) -> tuple[slice, slice]:
    abs_hr = np.abs(hr_component)
    peak_y, peak_x = np.unravel_index(int(np.argmax(abs_hr)), abs_hr.shape)
    half = box_size // 2
    y0 = max(0, min(abs_hr.shape[0] - box_size, peak_y - half))
    x0 = max(0, min(abs_hr.shape[1] - box_size, peak_x - half))
    return slice(y0, y0 + box_size), slice(x0, x0 + box_size)


def profile_coordinates(extent: list[float], shape: tuple[int, int], y_index: int) -> np.ndarray:
    x0, x1, y0, y1 = extent
    _ = y0, y1, y_index
    return np.linspace(x0, x1, shape[1])


def plot_zoom_profile(
    bundle: dict[str, np.ndarray],
    base: str,
    component: str,
    extent: list[float],
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    dpi: int,
) -> Path:
    comp_idx = COMPONENTS.index(component)
    hr = bundle["hr"][..., comp_idx]
    interp = bundle["interp"][..., comp_idx]
    pred = bundle["pred"][..., comp_idx]
    sparse = bundle["sparse"][..., comp_idx]
    y_slice, x_slice = choose_zoom_box(hr)
    arrays = {
        "Sparse": sparse[y_slice, x_slice],
        "Interp": interp[y_slice, x_slice],
        "ResShift": pred[y_slice, x_slice],
        "HR": hr[y_slice, x_slice],
    }
    err_arrays = {
        "|Interp-HR|": np.abs(arrays["Interp"] - arrays["HR"]),
        "|ResShift-HR|": np.abs(arrays["ResShift"] - arrays["HR"]),
    }
    field_lim = robust_sym_limit(list(arrays.values()), percentile=99.5)
    err_lim = robust_pos_limit(list(err_arrays.values()), percentile=99.0)

    x0, x1, y0, y1 = extent
    h, w = hr.shape
    zoom_extent = [
        x0 + (x1 - x0) * x_slice.start / w,
        x0 + (x1 - x0) * x_slice.stop / w,
        y0 + (y1 - y0) * y_slice.start / h,
        y0 + (y1 - y0) * y_slice.stop / h,
    ]

    fig = plt.figure(figsize=(15.5, 7.8), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        7,
        height_ratios=[1, 0.74],
        width_ratios=[1, 1, 1, 1, 0.04, 1, 0.04],
        left=0.045,
        right=0.985,
        bottom=0.08,
        top=0.89,
        wspace=0.08,
        hspace=0.32,
    )
    fig.suptitle(f"Zoom-in and amplitude profile on {base} ({component})", fontsize=14)
    field_im = None
    for col_idx, (title, data) in enumerate(arrays.items()):
        ax = fig.add_subplot(gs[0, col_idx])
        field_im = add_image(
            fig,
            ax,
            data,
            cmap="seismic",
            vmin=-field_lim,
            vmax=field_lim,
            extent=zoom_extent,
            title=title,
            show_ylabel=(col_idx == 0),
            show_xlabel=True,
            xlabel=xlabel,
            ylabel=ylabel,
        )
    cbar = fig.colorbar(field_im, cax=fig.add_subplot(gs[0, 4]))
    cbar.ax.set_title("value", fontsize=8, pad=4)
    cbar.ax.tick_params(labelsize=7)

    err_im = None
    for col_idx, (title, data) in enumerate(err_arrays.items(), start=5):
        ax = fig.add_subplot(gs[0, col_idx])
        err_im = add_image(
            fig,
            ax,
            data,
            cmap="magma",
            vmin=0.0,
            vmax=err_lim,
            extent=zoom_extent,
            title=title,
            show_ylabel=False,
            show_xlabel=True,
            xlabel=xlabel,
            ylabel=ylabel,
        )
    cbar = fig.colorbar(err_im, cax=fig.add_subplot(gs[0, 6]))
    cbar.ax.set_title("abs. err.", fontsize=8, pad=4)
    cbar.ax.tick_params(labelsize=7)

    profile_y = (y_slice.start + y_slice.stop) // 2
    xs = profile_coordinates(extent, hr.shape, profile_y)[x_slice]
    ax = fig.add_subplot(gs[1, :])
    ax.plot(xs, hr[profile_y, x_slice], label="HR", color="black", linewidth=2.0)
    ax.plot(xs, interp[profile_y, x_slice], label="Linear interpolation", color="#1f77b4", linewidth=1.8)
    ax.plot(xs, pred[profile_y, x_slice], label="XYZ-joint ResShift", color="#d62728", linewidth=1.8)
    ax.scatter(xs, sparse[profile_y, x_slice], label="Sparse samples / zero fill", color="#777777", s=8, alpha=0.55)
    ax.set_title("Horizontal amplitude profile through the zoomed high-response region", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(component)
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)

    out_path = out_dir / "figures" / f"fig_zoom_profile_{base}_{component.lower()}.png"
    savefig(fig, out_path, dpi)
    return out_path


def image_axis(
    ax: plt.Axes,
    data: np.ndarray,
    *,
    extent: list[float],
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    xlabel: str,
    ylabel: str,
    show_xlabel: bool,
    show_ylabel: bool,
    title_size: int = 12,
) -> matplotlib.image.AxesImage:
    image = ax.imshow(
        data,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=title_size, pad=7)
    ax.set_xlabel(xlabel if show_xlabel else "", fontsize=10)
    ax.set_ylabel(ylabel if show_ylabel else "", fontsize=10)
    if not show_ylabel:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal", adjustable="box")
    return image


def row_payload(
    bundle: dict[str, np.ndarray],
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str, float, float]:
    if name == "|V|":
        sparse = np.linalg.norm(bundle["sparse"], axis=-1)
        interp = np.linalg.norm(bundle["interp"], axis=-1)
        pred = np.linalg.norm(bundle["pred"], axis=-1)
        hr = np.linalg.norm(bundle["hr"], axis=-1)
        return sparse, interp, pred, hr, "Reds", "positive", 0.0, robust_pos_limit([sparse, interp, pred, hr], 99.5)

    comp_idx = COMPONENTS.index(name)
    sparse = bundle["sparse"][..., comp_idx]
    interp = bundle["interp"][..., comp_idx]
    pred = bundle["pred"][..., comp_idx]
    hr = bundle["hr"][..., comp_idx]
    lim = robust_sym_limit([interp, pred, hr], 99.5)
    return sparse, interp, pred, hr, "seismic", "signed", -lim, lim


def plot_ppt_main_comparison(
    bundle: dict[str, np.ndarray],
    base: str,
    extent: list[float],
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    dpi: int,
    rows: list[str],
    suffix: str,
) -> Path:
    fig_height = 4.15 * len(rows) + 0.95
    fig = plt.figure(figsize=(16.8, fig_height), constrained_layout=False)
    gs = fig.add_gridspec(
        len(rows),
        9,
        width_ratios=[1, 1, 1, 1, 0.045, 0.12, 1, 1, 0.045],
        left=0.045,
        right=0.985,
        bottom=0.08,
        top=0.86,
        wspace=0.16,
        hspace=0.33,
    )
    fig.suptitle(f"Sparse Wavefield Reconstruction ({base})", fontsize=17, y=0.965)

    field_titles = ["Sparse obs.", "Linear interp.", "ResShift SR", "Reference"]
    error_titles = ["Interp error", "ResShift error"]

    for row_idx, row_name in enumerate(rows):
        sparse, interp, pred, hr, cmap, _, field_vmin, field_vmax = row_payload(bundle, row_name)
        interp_err = np.abs(interp - hr)
        sr_err = np.abs(pred - hr)
        err_vmax = robust_pos_limit([interp_err, sr_err], 99.0)
        row_ylabel = f"{row_name}\n{ylabel}" if row_idx == 0 or len(rows) <= 2 else row_name

        field_im = None
        for col_idx, (title, data) in enumerate(zip(field_titles, [sparse, interp, pred, hr])):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            field_im = image_axis(
                ax,
                data,
                extent=extent,
                title=title,
                cmap=cmap,
                vmin=field_vmin,
                vmax=field_vmax,
                xlabel=xlabel,
                ylabel=row_ylabel,
                show_xlabel=(row_idx == len(rows) - 1),
                show_ylabel=(col_idx == 0),
            )
        cbar = fig.colorbar(field_im, cax=fig.add_subplot(gs[row_idx, 4]))
        cbar.ax.set_title("Value", fontsize=9, pad=5)
        cbar.ax.tick_params(labelsize=8)

        err_im = None
        for col_idx, (title, data) in zip([6, 7], zip(error_titles, [interp_err, sr_err])):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            err_im = image_axis(
                ax,
                data,
                extent=extent,
                title=title,
                cmap="magma",
                vmin=0.0,
                vmax=err_vmax,
                xlabel=xlabel,
                ylabel=ylabel,
                show_xlabel=(row_idx == len(rows) - 1),
                show_ylabel=False,
            )
        cbar = fig.colorbar(err_im, cax=fig.add_subplot(gs[row_idx, 8]))
        cbar.ax.set_title("Abs. err.", fontsize=9, pad=5)
        cbar.ax.tick_params(labelsize=8)

    out_path = out_dir / "figures_ppt_clean" / f"ppt_main_comparison_{suffix}_{base}.png"
    savefig(fig, out_path, dpi)
    return out_path


def zoom_payload(
    bundle: dict[str, np.ndarray],
    component: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], tuple[slice, slice], tuple[int, int]]:
    comp_idx = COMPONENTS.index(component)
    hr = bundle["hr"][..., comp_idx]
    y_slice, x_slice = choose_zoom_box(hr)
    arrays = {
        "Sparse": bundle["sparse"][y_slice, x_slice, comp_idx],
        "Interp": bundle["interp"][y_slice, x_slice, comp_idx],
        "ResShift": bundle["pred"][y_slice, x_slice, comp_idx],
        "HR": bundle["hr"][y_slice, x_slice, comp_idx],
    }
    err_arrays = {
        "Interp error": np.abs(arrays["Interp"] - arrays["HR"]),
        "ResShift error": np.abs(arrays["ResShift"] - arrays["HR"]),
    }
    return arrays, err_arrays, (y_slice, x_slice), hr.shape


def extent_for_slice(extent: list[float], shape: tuple[int, int], y_slice: slice, x_slice: slice) -> list[float]:
    x0, x1, y0, y1 = extent
    h, w = shape
    return [
        x0 + (x1 - x0) * x_slice.start / w,
        x0 + (x1 - x0) * x_slice.stop / w,
        y0 + (y1 - y0) * y_slice.start / h,
        y0 + (y1 - y0) * y_slice.stop / h,
    ]


def plot_ppt_zoom_profile(
    bundle: dict[str, np.ndarray],
    base: str,
    component: str,
    extent: list[float],
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    dpi: int,
) -> Path:
    arrays, err_arrays, slices, shape = zoom_payload(bundle, component)
    y_slice, x_slice = slices
    zoom_extent = extent_for_slice(extent, shape, y_slice, x_slice)
    field_lim = robust_sym_limit(list(arrays.values()), percentile=99.5)
    err_lim = robust_pos_limit(list(err_arrays.values()), percentile=99.0)

    fig = plt.figure(figsize=(15.8, 8.8), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        5,
        height_ratios=[1.0, 1.0, 0.78],
        width_ratios=[1, 1, 1, 1, 0.045],
        left=0.06,
        right=0.965,
        bottom=0.09,
        top=0.90,
        wspace=0.13,
        hspace=0.45,
    )
    fig.suptitle(f"Zoomed Wavefront Region and Amplitude Profile ({base}, {component})", fontsize=16, y=0.975)

    field_im = None
    for col_idx, (title, data) in enumerate(arrays.items()):
        ax = fig.add_subplot(gs[0, col_idx])
        field_im = image_axis(
            ax,
            data,
            extent=zoom_extent,
            title=title,
            cmap="seismic",
            vmin=-field_lim,
            vmax=field_lim,
            xlabel=xlabel,
            ylabel=ylabel,
            show_xlabel=True,
            show_ylabel=(col_idx == 0),
        )
    cbar = fig.colorbar(field_im, cax=fig.add_subplot(gs[0, 4]))
    cbar.ax.set_title("Value", fontsize=9, pad=5)
    cbar.ax.tick_params(labelsize=8)

    err_im = None
    for col_idx, (title, data) in zip([1, 2], err_arrays.items()):
        ax = fig.add_subplot(gs[1, col_idx])
        err_im = image_axis(
            ax,
            data,
            extent=zoom_extent,
            title=title,
            cmap="magma",
            vmin=0.0,
            vmax=err_lim,
            xlabel=xlabel,
            ylabel=ylabel,
            show_xlabel=True,
            show_ylabel=(col_idx == 1),
        )
    fig.add_subplot(gs[1, 0]).axis("off")
    fig.add_subplot(gs[1, 3]).axis("off")
    cbar = fig.colorbar(err_im, cax=fig.add_subplot(gs[1, 4]))
    cbar.ax.set_title("Abs. err.", fontsize=9, pad=5)
    cbar.ax.tick_params(labelsize=8)

    comp_idx = COMPONENTS.index(component)
    hr = bundle["hr"][..., comp_idx]
    interp = bundle["interp"][..., comp_idx]
    pred = bundle["pred"][..., comp_idx]
    sparse = bundle["sparse"][..., comp_idx]
    profile_y = (y_slice.start + y_slice.stop) // 2
    xs = profile_coordinates(extent, hr.shape, profile_y)[x_slice]

    ax = fig.add_subplot(gs[2, :4])
    ax.plot(xs, hr[profile_y, x_slice], label="HR", color="black", linewidth=2.2)
    ax.plot(xs, interp[profile_y, x_slice], label="Linear interp.", color="#1f77b4", linewidth=1.8)
    ax.plot(xs, pred[profile_y, x_slice], label="ResShift", color="#d62728", linewidth=1.8)
    ax.scatter(xs, sparse[profile_y, x_slice], label="Sparse obs.", color="#777777", s=10, alpha=0.55)
    ax.set_title("Amplitude profile through zoomed region", fontsize=12, pad=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(component)
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, loc="upper right", frameon=False)

    out_path = out_dir / "figures_ppt_clean" / f"ppt_zoom_profile_{base}_{component.lower()}.png"
    savefig(fig, out_path, dpi)
    return out_path


def select_trace_points(dataset_root: Path, case: str, trace_start: int, trace_end: int, component: str) -> list[tuple[str, int, int]]:
    comp_abs_sum = None
    mask_any = None
    for frame in range(trace_start, trace_end + 1):
        base = base_name(case, frame)
        hr = np.abs(load_field(dataset_root / "test" / "hr" / component / f"{base}.npy"))
        mask = load_mask(dataset_root, base)
        missing = ~mask
        comp_abs_sum = hr if comp_abs_sum is None else comp_abs_sum + hr
        mask_any = missing if mask_any is None else (mask_any | missing)
    assert comp_abs_sum is not None and mask_any is not None
    score = np.where(mask_any, comp_abs_sum, -np.inf)
    candidate_indices = np.argsort(score.reshape(-1))[::-1]
    points: list[tuple[str, int, int]] = []
    min_distance = 22.0
    for flat_idx in candidate_indices:
        if not np.isfinite(score.reshape(-1)[flat_idx]):
            break
        y, x = np.unravel_index(flat_idx, score.shape)
        too_close = any(math.hypot(y - prev_y, x - prev_x) < min_distance for _, prev_y, prev_x in points)
        if too_close:
            continue
        points.append((f"high-response missing #{len(points) + 1}", int(y), int(x)))
        if len(points) >= 6:
            break
    if len(points) < 6:
        for flat_idx in candidate_indices:
            if not np.isfinite(score.reshape(-1)[flat_idx]):
                break
            y, x = np.unravel_index(flat_idx, score.shape)
            key = (int(y), int(x))
            if any(key == (prev_y, prev_x) for _, prev_y, prev_x in points):
                continue
            points.append((f"missing point #{len(points) + 1}", int(y), int(x)))
            if len(points) >= 6:
                break
    return points


def waveform_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    pred_centered = pred - np.mean(pred)
    target_centered = target - np.mean(target)
    corr = float(
        np.dot(pred_centered, target_centered)
        / (np.linalg.norm(pred_centered) * np.linalg.norm(target_centered) + 1e-12)
    )
    peak_pred = int(np.argmax(np.abs(pred)))
    peak_target = int(np.argmax(np.abs(target)))
    peak_amp_err = float(abs(np.max(np.abs(pred)) - np.max(np.abs(target))))
    return {
        "trace_rmse": rmse,
        "trace_corr": corr,
        "arrival_index_error": float(abs(peak_pred - peak_target)),
        "peak_amplitude_error": peak_amp_err,
    }


def plot_waveform_traces(
    dataset_root: Path,
    prediction_map: dict[str, Path],
    case: str,
    trace_start: int,
    trace_end: int,
    component: str,
    out_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    points = select_trace_points(dataset_root, case, trace_start, trace_end, component)
    frames = list(range(trace_start, trace_end + 1))
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.0), sharex=True, constrained_layout=False)
    axes = axes.reshape(-1)
    rows: list[dict[str, float | str | int]] = []
    for ax, (label, y, x) in zip(axes, points):
        gt_values = []
        interp_values = []
        sr_values = []
        for frame in frames:
            base = base_name(case, frame)
            gt_values.append(load_field(dataset_root / "test" / "hr" / component / f"{base}.npy")[y, x])
            interp_values.append(load_field(dataset_root / "test" / "lr" / f"{component}_interp" / f"{base}.npy")[y, x])
            pred = load_xyz_prediction(prediction_map[base])
            sr_values.append(pred[y, x, COMPONENTS.index(component)])
        gt = np.asarray(gt_values)
        interp = np.asarray(interp_values)
        sr = np.asarray(sr_values)
        ax.plot(frames, gt, color="black", linewidth=2.0, label="HR")
        ax.plot(frames, interp, color="#1f77b4", linewidth=1.6, label="Linear interp")
        ax.plot(frames, sr, color="#d62728", linewidth=1.6, label="XYZ-joint ResShift")
        ax.set_title(f"{label}: y={y}, x={x}", fontsize=11)
        ax.grid(alpha=0.25)
        ax.set_xlabel("Frame index")
        ax.set_ylabel(component)
        for source, values in [("Interp", interp), ("XYZ-joint ResShift", sr)]:
            metrics = waveform_metrics(values, gt)
            rows.append({
                "point": label,
                "y": y,
                "x": x,
                "source": source,
                **metrics,
            })
    for ax in axes[len(points) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Waveform trace comparison on unobserved points ({case}, {component})", fontsize=14)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.13, wspace=0.22, hspace=0.28)
    out_path = out_dir / "figures" / f"fig_waveform_traces_{case}_{component.lower()}.png"
    savefig(fig, out_path, dpi)

    csv_path = out_dir / "tables" / f"table_waveform_trace_metrics_{case}_{component.lower()}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["point", "y", "x", "source", "trace_rmse", "trace_corr", "arrival_index_error", "peak_amplitude_error"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out_path, csv_path


def radial_spectrum(arr: np.ndarray, bins: int = 64) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float64)
    fft = np.fft.fftshift(np.fft.fft2(arr, norm="ortho"))
    power = np.abs(fft) ** 2
    h, w = arr.shape
    yy, xx = np.indices((h, w))
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rr_norm = rr / rr.max()
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    spectrum = np.zeros(bins, dtype=np.float64)
    for i in range(bins):
        mask = (rr_norm >= edges[i]) & (rr_norm < edges[i + 1])
        if np.any(mask):
            spectrum[i] = float(np.mean(power[mask]))
        else:
            spectrum[i] = np.nan
    return centers, spectrum


def plot_spectral_error(
    dataset_root: Path,
    prediction_map: dict[str, Path],
    case: str,
    trace_start: int,
    trace_end: int,
    component: str,
    out_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    interp_errors = []
    sr_errors = []
    hr_spectra = []
    centers = None
    for frame in range(trace_start, trace_end + 1):
        base = base_name(case, frame)
        hr = load_field(dataset_root / "test" / "hr" / component / f"{base}.npy")
        interp = load_field(dataset_root / "test" / "lr" / f"{component}_interp" / f"{base}.npy")
        pred = load_xyz_prediction(prediction_map[base])[..., COMPONENTS.index(component)]
        centers, hr_spec = radial_spectrum(hr)
        _, interp_err_spec = radial_spectrum(interp - hr)
        _, sr_err_spec = radial_spectrum(pred - hr)
        hr_spectra.append(hr_spec)
        interp_errors.append(interp_err_spec)
        sr_errors.append(sr_err_spec)
    assert centers is not None
    hr_mean = np.nanmean(np.asarray(hr_spectra), axis=0)
    interp_mean = np.nanmean(np.asarray(interp_errors), axis=0)
    sr_mean = np.nanmean(np.asarray(sr_errors), axis=0)
    rel_interp = interp_mean / (hr_mean + 1e-12)
    rel_sr = sr_mean / (hr_mean + 1e-12)

    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=False)
    ax.semilogy(centers, rel_interp, label="Linear interpolation", color="#1f77b4", linewidth=2.0)
    ax.semilogy(centers, rel_sr, label="XYZ-joint ResShift", color="#d62728", linewidth=2.0)
    ax.axvline(0.5, linestyle="--", color="gray", linewidth=1.2, label="Approx. sparse-grid Nyquist")
    ax.set_xlabel("Normalized radial wavenumber")
    ax.set_ylabel("Relative error-energy spectrum")
    ax.set_title(f"Radial spectral error on {case} ({component}, frames {trace_start}-{trace_end})")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = out_dir / "figures" / f"fig_radial_spectral_error_{case}_{component.lower()}.png"
    savefig(fig, out_path, dpi)

    csv_path = out_dir / "tables" / f"table_radial_spectral_error_{case}_{component.lower()}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["normalized_radial_wavenumber", "interp_relative_error_energy", "resshift_relative_error_energy"])
        writer.writerows(zip(centers, rel_interp, rel_sr))
    return out_path, csv_path


def plot_ppt_waveform_traces(
    dataset_root: Path,
    prediction_map: dict[str, Path],
    case: str,
    trace_start: int,
    trace_end: int,
    component: str,
    out_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    points = select_trace_points(dataset_root, case, trace_start, trace_end, component)
    frames = list(range(trace_start, trace_end + 1))
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 7.9), sharex=True, constrained_layout=False)
    axes = axes.reshape(-1)
    rows: list[dict[str, float | str | int]] = []

    for point_idx, (label, y, x) in enumerate(points, start=1):
        ax = axes[point_idx - 1]
        gt_values = []
        interp_values = []
        sr_values = []
        for frame in frames:
            base = base_name(case, frame)
            gt_values.append(load_field(dataset_root / "test" / "hr" / component / f"{base}.npy")[y, x])
            interp_values.append(load_field(dataset_root / "test" / "lr" / f"{component}_interp" / f"{base}.npy")[y, x])
            pred = load_xyz_prediction(prediction_map[base])
            sr_values.append(pred[y, x, COMPONENTS.index(component)])
        gt = np.asarray(gt_values)
        interp = np.asarray(interp_values)
        sr = np.asarray(sr_values)
        point_name = f"P{point_idx}"
        ax.plot(frames, gt, color="black", linewidth=2.0, label="HR")
        ax.plot(frames, interp, color="#1f77b4", linewidth=1.55, label="Linear interp.")
        ax.plot(frames, sr, color="#d62728", linewidth=1.55, label="ResShift")
        ax.set_title(f"{point_name}  (y={y}, x={x})", fontsize=12, pad=6)
        ax.grid(alpha=0.25)
        ax.set_xlabel("Frame")
        ax.set_ylabel(component)
        ax.tick_params(labelsize=9)
        for source, values in [("Interp", interp), ("XYZ-joint ResShift", sr)]:
            rows.append({
                "point": point_name,
                "point_type": label,
                "y": y,
                "x": x,
                "source": source,
                **waveform_metrics(values, gt),
            })

    for ax in axes[len(points) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.suptitle(f"Waveform Traces at Unobserved High-Response Points ({case}, {component})", fontsize=16, y=0.975)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.89, bottom=0.13, wspace=0.24, hspace=0.36)

    out_path = out_dir / "figures_ppt_clean" / f"ppt_waveform_traces_{case}_{component.lower()}.png"
    savefig(fig, out_path, dpi)

    csv_path = out_dir / "tables_ppt_clean" / f"ppt_waveform_trace_metrics_{case}_{component.lower()}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "point",
                "point_type",
                "y",
                "x",
                "source",
                "trace_rmse",
                "trace_corr",
                "arrival_index_error",
                "peak_amplitude_error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out_path, csv_path


def plot_ppt_spectral_error(
    dataset_root: Path,
    prediction_map: dict[str, Path],
    case: str,
    trace_start: int,
    trace_end: int,
    component: str,
    out_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    interp_errors = []
    sr_errors = []
    hr_spectra = []
    centers = None
    for frame in range(trace_start, trace_end + 1):
        base = base_name(case, frame)
        hr = load_field(dataset_root / "test" / "hr" / component / f"{base}.npy")
        interp = load_field(dataset_root / "test" / "lr" / f"{component}_interp" / f"{base}.npy")
        pred = load_xyz_prediction(prediction_map[base])[..., COMPONENTS.index(component)]
        centers, hr_spec = radial_spectrum(hr)
        _, interp_err_spec = radial_spectrum(interp - hr)
        _, sr_err_spec = radial_spectrum(pred - hr)
        hr_spectra.append(hr_spec)
        interp_errors.append(interp_err_spec)
        sr_errors.append(sr_err_spec)
    assert centers is not None
    hr_mean = np.nanmean(np.asarray(hr_spectra), axis=0)
    rel_interp = np.nanmean(np.asarray(interp_errors), axis=0) / (hr_mean + 1e-12)
    rel_sr = np.nanmean(np.asarray(sr_errors), axis=0) / (hr_mean + 1e-12)

    fig, ax = plt.subplots(figsize=(10.8, 6.1), constrained_layout=False)
    ax.semilogy(centers, rel_interp, label="Linear interp.", color="#1f77b4", linewidth=2.8)
    ax.semilogy(centers, rel_sr, label="ResShift", color="#d62728", linewidth=2.8)
    ax.axvline(0.5, linestyle="--", color="#6f6f6f", linewidth=1.6)
    ax.text(0.512, 0.92, "sparse-grid\nNyquist", transform=ax.get_xaxis_transform(), color="#555555", fontsize=10)
    ax.set_xlabel("Normalized radial wavenumber", fontsize=13)
    ax.set_ylabel("Relative error energy", fontsize=13)
    ax.set_title(f"Radial Spectral Error ({case}, {component})", fontsize=16, pad=12)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.24, which="both")
    ax.legend(frameon=False, fontsize=12, loc="upper right")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.14)

    out_path = out_dir / "figures_ppt_clean" / f"ppt_radial_spectral_error_{case}_{component.lower()}.png"
    savefig(fig, out_path, dpi)

    csv_path = out_dir / "tables_ppt_clean" / f"ppt_radial_spectral_error_{case}_{component.lower()}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["normalized_radial_wavenumber", "interp_relative_error_energy", "resshift_relative_error_energy"])
        writer.writerows(zip(centers, rel_interp, rel_sr))
    return out_path, csv_path


def write_component_region_table(summary_csv: Path, out_dir: Path) -> Path:
    if not summary_csv.exists():
        raise FileNotFoundError(summary_csv)
    rows = []
    with summary_csv.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["source"] in {"Interp", "XYZ-joint ResShift"} and row["scope"] in {"all", "missing", "active_missing"}:
                rows.append(row)
    by_key = {(row["component"], row["scope"], row["source"]): row for row in rows}
    out_rows = []
    for component in ["XYZ", *COMPONENTS]:
        for scope in ["all", "missing", "active_missing"]:
            interp = by_key[(component, scope, "Interp")]
            model = by_key[(component, scope, "XYZ-joint ResShift")]
            interp_rmse = float(interp["rmse"])
            model_rmse = float(model["rmse"])
            out_rows.append({
                "component": component,
                "scope": scope,
                "interp_rmse": interp_rmse,
                "resshift_rmse": model_rmse,
                "rmse_reduction_percent": 100.0 * (interp_rmse - model_rmse) / (interp_rmse + 1e-12),
                "interp_rfne": float(interp["rfne"]),
                "resshift_rfne": float(model["rfne"]),
                "interp_acc": float(interp["acc"]),
                "resshift_acc": float(model["acc"]),
                "resshift_peak_ratio": float(model["peak_ratio_mean"]),
            })
    out_path = out_dir / "tables" / "table_component_region_breakdown.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        fieldnames = list(out_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return out_path


def write_main_result_table(summary_csv: Path, out_dir: Path) -> Path:
    if not summary_csv.exists():
        raise FileNotFoundError(summary_csv)
    wanted = {
        ("XYZ", "all"),
        ("XYZ", "missing"),
        ("XYZ", "active_missing"),
        ("Vx", "active_missing"),
        ("Vy", "active_missing"),
        ("Vz", "active_missing"),
    }
    rows = []
    with summary_csv.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["source"] in {"Interp", "XYZ-joint ResShift"} and (row["component"], row["scope"]) in wanted:
                rows.append({
                    "component": row["component"],
                    "scope": row["scope"],
                    "method": row["source"],
                    "rmse": float(row["rmse"]),
                    "mae": float(row["mae"]),
                    "rfne": float(row["rfne"]),
                    "acc": float(row["acc"]),
                    "p99_abs_error_mean": float(row["p99_abs_error_mean"]),
                    "max_abs_error": float(row["max_abs_error"]),
                    "peak_ratio_mean": float(row["peak_ratio_mean"]),
                })
    out_path = out_dir / "tables" / "table_main_quantitative_current.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_readme(out_dir: Path, outputs: list[Path], args: argparse.Namespace) -> Path:
    readme = out_dir / "README.md"
    lines = [
        "# Bohai paper-results package v1",
        "",
        "This folder contains a paper-style result package generated from existing predictions only. No model was retrained.",
        "",
        "## Source",
        "",
        f"- Dataset root: `{args.dataset_root}`",
        f"- Prediction dir: `{args.prediction_dir}`",
        f"- Case/frame for qualitative figures: `{args.case}_{args.frame:06d}`",
        f"- Trace/spectrum frames: `{args.trace_start}` to `{args.trace_end}`",
        "",
        "## Generated artifacts",
        "",
    ]
    for path in outputs:
        lines.append(f"- `{path.relative_to(out_dir)}`")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- Current tables compare linear interpolation and XYZ-joint ResShift only.",
            "- These figures support a preliminary paper-result package, but a full paper still needs unified EDSR/UNet/FNO/SwinIR baselines, clean ablations, robustness tests, and efficiency measurements.",
            "- The spectral plot reports relative error energy versus normalized radial wavenumber. The dashed line marks an approximate sparse-grid Nyquist reference; conclusions should be limited to verifiable frequency bands.",
            "",
        ]
    )
    readme.write_text("\n".join(lines), encoding="utf-8")
    return readme


def main() -> None:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.prediction_dir = args.prediction_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    prediction_map = resolve_prediction_map(args.prediction_dir)
    base = base_name(args.case, args.frame)
    bundle = load_frame_bundle(args.dataset_root, prediction_map, base)
    extent, xlabel, ylabel = load_coordinate_extent(args.dataset_root)
    summary_csv = args.prediction_dir.parent / "xyz_eval" / "model_summary_xyz.csv"

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 9,
    })

    outputs: list[Path] = []
    outputs.append(write_main_result_table(summary_csv, args.out_dir))
    outputs.append(write_component_region_table(summary_csv, args.out_dir))
    outputs.append(plot_main_qualitative(bundle, base, extent, xlabel, ylabel, args.out_dir, args.dpi))
    outputs.append(plot_zoom_profile(bundle, base, args.component, extent, xlabel, ylabel, args.out_dir, args.dpi))
    outputs.append(
        plot_ppt_main_comparison(
            bundle,
            base,
            extent,
            xlabel,
            ylabel,
            args.out_dir,
            args.dpi,
            ["Vz", "|V|"],
            "vz_magnitude",
        )
    )
    outputs.append(
        plot_ppt_main_comparison(
            bundle,
            base,
            extent,
            xlabel,
            ylabel,
            args.out_dir,
            args.dpi,
            list(COMPONENTS),
            "xyz_components",
        )
    )
    outputs.append(plot_ppt_zoom_profile(bundle, base, args.component, extent, xlabel, ylabel, args.out_dir, args.dpi))
    trace_fig, trace_csv = plot_waveform_traces(
        args.dataset_root,
        prediction_map,
        args.case,
        args.trace_start,
        args.trace_end,
        args.component,
        args.out_dir,
        args.dpi,
    )
    outputs.extend([trace_fig, trace_csv])
    ppt_trace_fig, ppt_trace_csv = plot_ppt_waveform_traces(
        args.dataset_root,
        prediction_map,
        args.case,
        args.trace_start,
        args.trace_end,
        args.component,
        args.out_dir,
        args.dpi,
    )
    outputs.extend([ppt_trace_fig, ppt_trace_csv])
    spectral_fig, spectral_csv = plot_spectral_error(
        args.dataset_root,
        prediction_map,
        args.case,
        args.trace_start,
        args.trace_end,
        args.component,
        args.out_dir,
        args.dpi,
    )
    outputs.extend([spectral_fig, spectral_csv])
    ppt_spectral_fig, ppt_spectral_csv = plot_ppt_spectral_error(
        args.dataset_root,
        prediction_map,
        args.case,
        args.trace_start,
        args.trace_end,
        args.component,
        args.out_dir,
        args.dpi,
    )
    outputs.extend([ppt_spectral_fig, ppt_spectral_csv])
    outputs.append(write_readme(args.out_dir, outputs, args))

    manifest = {
        "dataset_root": str(args.dataset_root),
        "prediction_dir": str(args.prediction_dir),
        "out_dir": str(args.out_dir),
        "outputs": [str(path) for path in outputs],
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    outputs.append(manifest_path)

    print(f"Generated {len(outputs)} paper-result artifacts under {args.out_dir}")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
