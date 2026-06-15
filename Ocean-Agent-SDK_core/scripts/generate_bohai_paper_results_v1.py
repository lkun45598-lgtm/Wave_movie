from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COMPONENTS = ("Vx", "Vy", "Vz")
SPARSE_COMPONENTS = ("Vx_sparse", "Vy_sparse", "Vz_sparse")
INTERP_COMPONENTS = ("Vx_interp", "Vy_interp", "Vz_interp")
EPS = 1e-12

DEFAULT_RUN_ROOT = Path(
    "/data1/user/lz/wave_movie/testouts/"
    "Resshift_SparseMask2xObserved_XYZ_MSEAux_BS32_200ep"
)
DEFAULT_DATASET_ROOT = Path("/data/Bohai_Sea/process_data_sparsemask_2x")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paper-style Bohai XYZ sparse reconstruction result package v1."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_RUN_ROOT / "predictions")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_RUN_ROOT / "xyz_eval")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_ROOT / "paper_results_v1")
    parser.add_argument("--case", default="S1_TTTZ")
    parser.add_argument("--qualitative-frame", type=int, default=50)
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=100)
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def base_name(case: str, frame: int) -> str:
    return f"{case}_{frame:06d}"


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


def load_prediction(prediction_dir: Path, base: str) -> np.ndarray:
    path = prediction_dir / f"{base}_sr.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.asarray(np.load(path), dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] != len(COMPONENTS):
        raise ValueError(f"Expected [H,W,3] prediction, got {arr.shape}: {path}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values found in {path}")
    return arr.astype(np.float32, copy=False)


def load_mask(dataset_root: Path, base: str) -> np.ndarray:
    return load_field(dataset_root / "test" / "lr" / "mask_observed" / f"{base}.npy") > 0.5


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


def finite_abs_concat(arrays: list[np.ndarray]) -> np.ndarray:
    values = [np.abs(np.asarray(arr, dtype=np.float64)).ravel() for arr in arrays]
    merged = np.concatenate(values)
    return merged[np.isfinite(merged)]


def robust_sym_limit(arrays: list[np.ndarray], percentile: float = 99.5) -> float:
    values = finite_abs_concat(arrays)
    if values.size == 0:
        return 1.0
    return max(float(np.percentile(values, percentile)), 1e-6)


def robust_pos_limit(arrays: list[np.ndarray], percentile: float = 99.0) -> float:
    values = finite_abs_concat(arrays)
    if values.size == 0:
        return 1.0
    return max(float(np.percentile(values, percentile)), 1e-6)


def magnitude(field: np.ndarray) -> np.ndarray:
    return np.linalg.norm(field, axis=-1)


def style_map_axis(ax: plt.Axes, xlabel: str, ylabel: str, row_label: str | None = None) -> None:
    ax.set_xlabel(xlabel, fontsize=8, labelpad=2)
    ax.tick_params(axis="both", labelsize=7, length=2)
    if row_label:
        ax.set_ylabel(f"{row_label}\n{ylabel}", fontsize=9, labelpad=4)
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def plot_main_qualitative(
    dataset_root: Path,
    prediction_dir: Path,
    out_dir: Path,
    case: str,
    frame: int,
    dpi: int,
) -> Path:
    base = base_name(case, frame)
    hr = load_stack(dataset_root, "hr", COMPONENTS, base)
    sparse = load_stack(dataset_root, "lr", SPARSE_COMPONENTS, base)
    interp = load_stack(dataset_root, "lr", INTERP_COMPONENTS, base)
    pred = load_prediction(prediction_dir, base)
    extent, xlabel, ylabel = load_coordinate_extent(dataset_root)

    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []
    for idx, component in enumerate(COMPONENTS):
        rows.append((component, sparse[..., idx], interp[..., idx], pred[..., idx], hr[..., idx], "seismic"))
    rows.append(("|V|", magnitude(sparse), magnitude(interp), magnitude(pred), magnitude(hr), "Reds"))

    field_titles = [
        "Sparse observation\n25% regular grid",
        "Linear interpolation\nfull-grid anchor",
        "ResShift reconstruction\nXYZ 5-frame condition",
        "Full-field reference\nHR target",
    ]
    error_titles = [
        "Interpolation error\n|Interp - HR|",
        "ResShift error\n|SR - HR|",
    ]

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )
    fig = plt.figure(figsize=(16.8, 10.0), constrained_layout=False)
    gs = fig.add_gridspec(
        len(rows),
        9,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.045, 0.08, 1.0, 1.0, 0.045],
        left=0.045,
        right=0.985,
        top=0.925,
        bottom=0.075,
        hspace=0.18,
        wspace=0.045,
    )

    for row, (row_name, sparse_arr, interp_arr, pred_arr, hr_arr, cmap) in enumerate(rows):
        fields = [sparse_arr, interp_arr, pred_arr, hr_arr]
        errors = [np.abs(interp_arr - hr_arr), np.abs(pred_arr - hr_arr)]
        if row_name == "|V|":
            field_vmin, field_vmax = 0.0, robust_pos_limit(fields, percentile=99.5)
        else:
            field_lim = robust_sym_limit(fields, percentile=99.5)
            field_vmin, field_vmax = -field_lim, field_lim
        err_vmax = robust_pos_limit(errors, percentile=99.0)

        field_im = None
        for col, data in enumerate(fields):
            ax = fig.add_subplot(gs[row, col])
            field_im = ax.imshow(
                data,
                origin="lower",
                extent=extent,
                cmap=cmap,
                vmin=field_vmin,
                vmax=field_vmax,
                interpolation="nearest",
            )
            if row == 0:
                ax.set_title(field_titles[col], pad=5)
            style_map_axis(ax, xlabel, ylabel, row_name if col == 0 else None)

        cax = fig.add_subplot(gs[row, 4])
        cbar = fig.colorbar(field_im, cax=cax)
        cbar.ax.tick_params(labelsize=7, length=2)
        cbar.ax.set_title("value", fontsize=8, pad=4)

        err_im = None
        for col, data in zip((6, 7), errors):
            ax = fig.add_subplot(gs[row, col])
            err_im = ax.imshow(
                data,
                origin="lower",
                extent=extent,
                cmap="magma",
                vmin=0.0,
                vmax=err_vmax,
                interpolation="nearest",
            )
            if row == 0:
                ax.set_title(error_titles[col - 6], pad=5)
            style_map_axis(ax, xlabel, ylabel, None)

        cax = fig.add_subplot(gs[row, 8])
        cbar = fig.colorbar(err_im, cax=cax)
        cbar.ax.tick_params(labelsize=7, length=2)
        cbar.ax.set_title("abs. err.", fontsize=8, pad=4)

    fig.suptitle(f"Bohai XYZ sparse wavefield reconstruction: {base}", fontsize=13, y=0.982)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"fig_main_qualitative_xyz_{base}.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def read_metric_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    with csv_path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def write_component_region_tables(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    rows = read_metric_rows(eval_dir / "model_summary_xyz.csv")
    wanted_sources = {"Interp", "XYZ-joint ResShift"}
    wanted_scopes = ("all", "missing", "active_missing")
    wanted_components = ("XYZ", "Vx", "Vy", "Vz")

    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        key = (row["component"], row["source"], row["scope"])
        indexed[key] = row

    out_rows: list[dict[str, object]] = []
    for component in wanted_components:
        for scope in wanted_scopes:
            interp = indexed[(component, "Interp", scope)]
            sr = indexed[(component, "XYZ-joint ResShift", scope)]
            interp_rmse = float(interp["rmse"])
            sr_rmse = float(sr["rmse"])
            reduction = (interp_rmse - sr_rmse) / max(interp_rmse, EPS) * 100.0
            out_rows.append(
                {
                    "component": component,
                    "region": scope,
                    "interp_rmse": interp_rmse,
                    "resshift_rmse": sr_rmse,
                    "rmse_reduction_percent": reduction,
                    "resshift_rfne": float(sr["rfne"]),
                    "resshift_acc": float(sr["acc"]),
                    "resshift_peak_ratio": float(sr["peak_ratio_mean"]),
                    "resshift_p99_abs_error_mean": float(sr["p99_abs_error_mean"]),
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "table_component_region_metrics.csv"
    fieldnames = list(out_rows[0].keys())
    with csv_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    md_out = out_dir / "table_component_region_metrics.md"
    with md_out.open("w") as f:
        f.write("# Component and Region Metrics\n\n")
        f.write("| Component | Region | Interp RMSE | ResShift RMSE | RMSE reduction | ResShift RFNE | ResShift ACC | Peak ratio |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for row in out_rows:
            f.write(
                "| {component} | {region} | {interp_rmse:.5f} | {resshift_rmse:.5f} | "
                "{rmse_reduction_percent:.1f}% | {resshift_rfne:.3f} | {resshift_acc:.3f} | "
                "{resshift_peak_ratio:.3f} |\n".format(**row)
            )
    return csv_out, md_out


def frame_bases(case: str, start: int, end: int) -> list[str]:
    return [base_name(case, frame) for frame in range(start, end + 1)]


def greedy_peak_points(
    hr_magnitude: np.ndarray,
    missing_mask: np.ndarray,
    count: int = 6,
    min_distance: float = 22.0,
) -> list[tuple[int, int]]:
    peak = np.max(hr_magnitude, axis=0)
    score = np.where(missing_mask, peak, -np.inf)
    order = np.argsort(score.ravel())[::-1]
    height, width = score.shape
    selected: list[tuple[int, int]] = []
    for flat in order:
        value = score.ravel()[flat]
        if not np.isfinite(value):
            break
        y, x = divmod(int(flat), width)
        if all(math.hypot(y - py, x - px) >= min_distance for py, px in selected):
            selected.append((y, x))
            if len(selected) >= count:
                break
    if len(selected) < count:
        raise RuntimeError(f"Only selected {len(selected)} trace points")
    return selected


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= EPS:
        return float("nan")
    return float(np.dot(a, b) / denom)


def write_trace_metrics(
    out_dir: Path,
    points: list[tuple[int, int]],
    frames: list[int],
    gt: np.ndarray,
    interp: np.ndarray,
    pred: np.ndarray,
) -> tuple[Path, Path]:
    points_out = out_dir / "waveform_trace_points.csv"
    metrics_out = out_dir / "waveform_trace_metrics.csv"
    with points_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["point_id", "y_index", "x_index", "peak_frame", "peak_abs_vz"])
        writer.writeheader()
        for idx, (y, x) in enumerate(points, start=1):
            series = gt[:, y, x]
            peak_idx = int(np.argmax(np.abs(series)))
            writer.writerow(
                {
                    "point_id": idx,
                    "y_index": y,
                    "x_index": x,
                    "peak_frame": frames[peak_idx],
                    "peak_abs_vz": float(np.max(np.abs(series))),
                }
            )
    with metrics_out.open("w", newline="") as f:
        fieldnames = [
            "point_id",
            "method",
            "waveform_corr",
            "rmse",
            "peak_abs_error",
            "arrival_frame_error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (y, x) in enumerate(points, start=1):
            target = gt[:, y, x]
            target_peak = int(np.argmax(np.abs(target)))
            for method, arr in (("Interp", interp), ("ResShift", pred)):
                series = arr[:, y, x]
                rmse = float(np.sqrt(np.mean((series - target) ** 2)))
                peak_abs_error = float(abs(np.max(np.abs(series)) - np.max(np.abs(target))))
                arrival_error = int(np.argmax(np.abs(series))) - target_peak
                writer.writerow(
                    {
                        "point_id": idx,
                        "method": method,
                        "waveform_corr": correlation(series, target),
                        "rmse": rmse,
                        "peak_abs_error": peak_abs_error,
                        "arrival_frame_error": arrival_error,
                    }
                )
    return points_out, metrics_out


def plot_waveform_traces(
    dataset_root: Path,
    prediction_dir: Path,
    out_dir: Path,
    case: str,
    frame_start: int,
    frame_end: int,
    dpi: int,
) -> tuple[Path, Path, Path]:
    frames = list(range(frame_start, frame_end + 1))
    bases = frame_bases(case, frame_start, frame_end)

    hr_xyz = []
    interp_xyz = []
    pred_xyz = []
    for base in bases:
        hr_xyz.append(load_stack(dataset_root, "hr", COMPONENTS, base))
        interp_xyz.append(load_stack(dataset_root, "lr", INTERP_COMPONENTS, base))
        pred_xyz.append(load_prediction(prediction_dir, base))
    hr_xyz_arr = np.stack(hr_xyz, axis=0)
    interp_xyz_arr = np.stack(interp_xyz, axis=0)
    pred_xyz_arr = np.stack(pred_xyz, axis=0)
    hr_vmag = np.linalg.norm(hr_xyz_arr, axis=-1)
    missing_mask = ~load_mask(dataset_root, bases[0])
    points = greedy_peak_points(hr_vmag, missing_mask, count=6, min_distance=24.0)

    vz_idx = COMPONENTS.index("Vz")
    gt_vz = hr_xyz_arr[..., vz_idx]
    interp_vz = interp_xyz_arr[..., vz_idx]
    pred_vz = pred_xyz_arr[..., vz_idx]
    points_csv, metrics_csv = write_trace_metrics(out_dir, points, frames, gt_vz, interp_vz, pred_vz)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.5), constrained_layout=False, sharex=True)
    axes = axes.ravel()
    for idx, ((y, x), ax) in enumerate(zip(points, axes), start=1):
        ax.plot(frames, gt_vz[:, y, x], color="black", linewidth=1.8, label="HR")
        ax.plot(frames, interp_vz[:, y, x], color="#2f6f9f", linewidth=1.4, label="Interp")
        ax.plot(frames, pred_vz[:, y, x], color="#c43c39", linewidth=1.4, label="ResShift")
        ax.axhline(0.0, color="0.75", linewidth=0.7)
        ax.set_title(f"Point {idx}: missing grid ({y}, {x})")
        ax.set_ylabel("Vz")
        ax.grid(True, alpha=0.25, linewidth=0.6)
    for ax in axes[-3:]:
        ax.set_xlabel("Frame index")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(f"Vz waveform traces at selected unobserved points: {case}", fontsize=14, y=0.98)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.91, bottom=0.12, hspace=0.28, wspace=0.18)
    out_path = out_dir / f"fig_waveform_traces_vz_{case}.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path, points_csv, metrics_csv


def radial_error_spectrum(error: np.ndarray, bins: int = 72) -> tuple[np.ndarray, np.ndarray]:
    height, width = error.shape
    fft = np.fft.fftshift(np.fft.fft2(error))
    energy = np.abs(fft) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = np.linspace(0.0, float(radius.max()), bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    spectrum = np.empty(bins, dtype=np.float64)
    for idx in range(bins):
        mask = (radius >= edges[idx]) & (radius < edges[idx + 1])
        spectrum[idx] = float(np.mean(energy[mask])) if np.any(mask) else np.nan
    return centers, spectrum


def save_spectrum_csv(path: Path, freq: np.ndarray, interp: np.ndarray, pred: np.ndarray) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["normalized_frequency", "interp_error_energy", "resshift_error_energy"])
        writer.writeheader()
        for frequency, interp_value, pred_value in zip(freq, interp, pred):
            writer.writerow(
                {
                    "normalized_frequency": float(frequency),
                    "interp_error_energy": float(interp_value),
                    "resshift_error_energy": float(pred_value),
                }
            )


def plot_spectrum_error(
    dataset_root: Path,
    prediction_dir: Path,
    out_dir: Path,
    case: str,
    frame_start: int,
    frame_end: int,
    target: str,
    dpi: int,
) -> tuple[Path, Path]:
    if target not in {"Vz", "magnitude"}:
        raise ValueError(f"Unsupported spectrum target: {target}")
    frames = list(range(frame_start, frame_end + 1))
    interp_spectra = []
    pred_spectra = []
    freq = None
    for frame in frames:
        base = base_name(case, frame)
        hr = load_stack(dataset_root, "hr", COMPONENTS, base)
        interp = load_stack(dataset_root, "lr", INTERP_COMPONENTS, base)
        pred = load_prediction(prediction_dir, base)
        if target == "Vz":
            idx = COMPONENTS.index("Vz")
            hr_arr = hr[..., idx]
            interp_arr = interp[..., idx]
            pred_arr = pred[..., idx]
        else:
            hr_arr = magnitude(hr)
            interp_arr = magnitude(interp)
            pred_arr = magnitude(pred)
        freq_current, interp_spec = radial_error_spectrum(interp_arr - hr_arr)
        _, pred_spec = radial_error_spectrum(pred_arr - hr_arr)
        freq = freq_current
        interp_spectra.append(interp_spec)
        pred_spectra.append(pred_spec)

    interp_mean = np.nanmean(np.stack(interp_spectra, axis=0), axis=0)
    pred_mean = np.nanmean(np.stack(pred_spectra, axis=0), axis=0)
    csv_path = out_dir / f"spectrum_error_{target}_{case}.csv"
    save_spectrum_csv(csv_path, freq, interp_mean, pred_mean)

    fig, ax = plt.subplots(figsize=(8.3, 5.4), constrained_layout=False)
    ax.plot(freq, interp_mean + EPS, color="#2f6f9f", linewidth=2.0, label="Interp error")
    ax.plot(freq, pred_mean + EPS, color="#c43c39", linewidth=2.0, label="ResShift error")
    ax.axvline(0.25, color="0.25", linestyle="--", linewidth=1.2, label="2x sparse-grid Nyquist")
    ax.set_yscale("log")
    ax.set_xlabel("Normalized spatial frequency (cycles / grid interval)")
    ax.set_ylabel("Mean Fourier error energy")
    ax.set_title(f"Radial error-energy spectrum ({target}, {case}, frames {frame_start}-{frame_end})")
    ax.grid(True, which="both", alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = out_dir / f"fig_spectrum_error_{target}_{case}.png"
    fig.savefig(fig_path, dpi=dpi)
    plt.close(fig)
    return fig_path, csv_path


def write_readme(out_dir: Path, outputs: dict[str, Path], case: str, qualitative_frame: int) -> Path:
    readme = out_dir / "README.md"
    with readme.open("w") as f:
        f.write("# Bohai Paper Results Package v1\n\n")
        f.write("This package is generated from existing XYZ-joint ResShift predictions only. ")
        f.write("It does not retrain any model and should be treated as a paper/PPT result draft, ")
        f.write("not as the final multi-baseline experiment suite.\n\n")
        f.write("## Scope\n\n")
        f.write("- Task: same-grid sparse wavefield reconstruction with 25% regular observations.\n")
        f.write("- Case used for figures: `{}`.\n".format(case))
        f.write("- Qualitative frame: `{}`.\n".format(base_name(case, qualitative_frame)))
        f.write("- Compared methods in this v1 package: `Linear interpolation` and `XYZ-joint ResShift`.\n")
        f.write("- Missing for a full paper: EDSR/UNet/FNO/SwinIR baselines, clean ablations, robustness, and efficiency sweeps.\n\n")
        f.write("## Generated Artifacts\n\n")
        for name, path in outputs.items():
            f.write(f"- `{name}`: `{path.name}`\n")
    return readme


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    prediction_dir = args.prediction_dir.resolve()
    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    outputs["main_qualitative"] = plot_main_qualitative(
        dataset_root,
        prediction_dir,
        out_dir,
        args.case,
        args.qualitative_frame,
        args.dpi,
    )
    table_csv, table_md = write_component_region_tables(eval_dir, out_dir)
    outputs["component_region_table_csv"] = table_csv
    outputs["component_region_table_md"] = table_md

    trace_fig, trace_points, trace_metrics = plot_waveform_traces(
        dataset_root,
        prediction_dir,
        out_dir,
        args.case,
        args.frame_start,
        args.frame_end,
        args.dpi,
    )
    outputs["waveform_trace_figure"] = trace_fig
    outputs["waveform_trace_points"] = trace_points
    outputs["waveform_trace_metrics"] = trace_metrics

    spectrum_vz_fig, spectrum_vz_csv = plot_spectrum_error(
        dataset_root,
        prediction_dir,
        out_dir,
        args.case,
        args.frame_start,
        args.frame_end,
        "Vz",
        args.dpi,
    )
    outputs["spectrum_vz_figure"] = spectrum_vz_fig
    outputs["spectrum_vz_csv"] = spectrum_vz_csv
    spectrum_mag_fig, spectrum_mag_csv = plot_spectrum_error(
        dataset_root,
        prediction_dir,
        out_dir,
        args.case,
        args.frame_start,
        args.frame_end,
        "magnitude",
        args.dpi,
    )
    outputs["spectrum_magnitude_figure"] = spectrum_mag_fig
    outputs["spectrum_magnitude_csv"] = spectrum_mag_csv
    outputs["readme"] = write_readme(out_dir, outputs, args.case, args.qualitative_frame)

    print(f"Saved paper results package: {out_dir}")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
