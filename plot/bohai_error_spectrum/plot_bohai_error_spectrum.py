#!/usr/bin/env python3
"""Plot Bohai wavefield error-energy spectra.

This is the Bohai-specific counterpart of the older RBC/ERA5 spectrum scripts.
It supports the current Ocean-Agent-SDK training outputs:

1. Deterministic baselines saved as ``test_samples.npz``.
2. ResShift/full prediction folders saved as ``predictions/{frame}_sr.npy``.
3. Interpolation baseline from the processed Bohai LR ``*_interp`` channels.

Default behavior plots all completed baseline ``test_samples.npz`` models plus
ResShift for the first saved test sample.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.transforms import blended_transform_factory


DATA_ROOT = Path("/data/Bohai_Sea/process_data_sparsemask_2x")
OUT_ROOT = Path("/data1/user/lz/wave_movie/testouts/bohai_error_spectrum")
BASELINE_ROOT = Path("/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x")
RESSHIFT_ROOT = Path(
    "/data1/user/lz/wave_movie/testouts/"
    "Resshift_SparseMask2xObserved_XYZ_MSEAux_BS32_200ep"
)

COMPONENT_INDEX = {"Vx": 0, "Vy": 1, "Vz": 2}
INTERP_CHANNELS = {"Vx": 15, "Vy": 17, "Vz": 19}
SPARSE_CHANNELS = {"Vx": 14, "Vy": 16, "Vz": 18}


@dataclass(frozen=True)
class SampleModel:
    slug: str
    label: str
    path: Path
    color: str
    linestyle: str = "-"
    linewidth: float = 1.8


@dataclass(frozen=True)
class PredictionDirModel:
    slug: str
    label: str
    prediction_dir: Path
    color: str
    linestyle: str = "-"
    linewidth: float = 2.2


SAMPLE_MODELS = [
    SampleModel(
        "unet2d",
        "UNet2d",
        BASELINE_ROOT / "unet2d_gpu0" / "test_samples.npz",
        "#4c78a8",
    ),
    SampleModel(
        "edsr",
        "EDSR",
        BASELINE_ROOT / "edsr_restoration_gpu1" / "test_samples.npz",
        "#f58518",
    ),
    SampleModel(
        "temporal3dunet",
        "Temporal3DUNet",
        BASELINE_ROOT / "temporal3dunet_gpu2" / "test_samples.npz",
        "#54a24b",
    ),
    SampleModel(
        "swinir",
        "SwinIR",
        BASELINE_ROOT / "swinir_restoration_gpu0" / "test_samples.npz",
        "#e45756",
    ),
    SampleModel(
        "fno2d",
        "FNO2d",
        BASELINE_ROOT / "fno2d_modes24_gpu0" / "test_samples.npz",
        "#72b7b2",
    ),
    SampleModel(
        "m2no2d",
        "M2NO2d",
        BASELINE_ROOT / "m2no2d_gpu1" / "test_samples.npz",
        "#b279a2",
    ),
    SampleModel(
        "mwt2d",
        "MWT2d",
        BASELINE_ROOT / "mwt2d_gpu2" / "test_samples.npz",
        "#ff9da6",
    ),
    SampleModel(
        "swin_transformer",
        "Swin Transformer",
        BASELINE_ROOT / "swin_transformer_gpu3" / "test_samples.npz",
        "#9d755d",
    ),
    SampleModel(
        "galerkin_transformer",
        "Galerkin Transformer",
        BASELINE_ROOT / "galerkin_transformer_gpu4" / "test_samples.npz",
        "#bab0ac",
    ),
]

PREDICTION_DIR_MODELS = [
    PredictionDirModel(
        "resshift",
        "ResShift",
        RESSHIFT_ROOT / "predictions",
        "#7b2d8b",
        linestyle="-",
        linewidth=2.6,
    )
]


def _parse_csv_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _as_string(value) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    if arr.size == 1:
        return str(arr.reshape(-1)[0])
    return str(arr)


def _offset_frame_name(frame_name: str, offset: int) -> str:
    """Offset trailing 6-digit frame id in a name like S1_TTTZ_000001."""
    if offset == 0:
        return frame_name
    match = re.match(r"^(.*_)(\d{6})$", frame_name)
    if not match:
        return frame_name
    prefix, frame = match.groups()
    return f"{prefix}{int(frame) + offset:06d}"


def _load_test_samples(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    return dict(np.load(path, allow_pickle=True))


def _first_available_sample_npz(models: list[SampleModel]) -> Path:
    for model in models:
        if model.path.exists():
            return model.path
    raise FileNotFoundError("No baseline test_samples.npz was found.")


def _component_from_xyz(xyz: np.ndarray, component: str) -> np.ndarray:
    if component == "magnitude":
        return np.sqrt(np.sum(np.square(xyz[..., :3]), axis=-1))
    if component not in COMPONENT_INDEX:
        raise ValueError(f"Unsupported component: {component}")
    return xyz[..., COMPONENT_INDEX[component]]


def _interp_from_lr(lr: np.ndarray, component: str) -> np.ndarray:
    if component == "magnitude":
        parts = [lr[..., INTERP_CHANNELS[name]] for name in ("Vx", "Vy", "Vz")]
        return np.sqrt(np.sum(np.square(np.stack(parts, axis=-1)), axis=-1))
    return lr[..., INTERP_CHANNELS[component]]


def _sparse_from_lr(lr: np.ndarray, component: str) -> np.ndarray:
    if component == "magnitude":
        parts = [lr[..., SPARSE_CHANNELS[name]] for name in ("Vx", "Vy", "Vz")]
        return np.sqrt(np.sum(np.square(np.stack(parts, axis=-1)), axis=-1))
    return lr[..., SPARSE_CHANNELS[component]]


def _load_hr_from_data_root(frame_name: str, component: str) -> np.ndarray:
    if component == "magnitude":
        parts = [
            np.load(DATA_ROOT / "test" / "hr" / name / f"{frame_name}.npy")
            for name in ("Vx", "Vy", "Vz")
        ]
        return np.sqrt(np.sum(np.square(np.stack(parts, axis=-1)), axis=-1))
    return np.load(DATA_ROOT / "test" / "hr" / component / f"{frame_name}.npy")


def _load_interp_from_data_root(frame_name: str, component: str) -> np.ndarray:
    if component == "magnitude":
        parts = [
            np.load(DATA_ROOT / "test" / "lr" / f"{name}_interp" / f"{frame_name}.npy")
            for name in ("Vx", "Vy", "Vz")
        ]
        return np.sqrt(np.sum(np.square(np.stack(parts, axis=-1)), axis=-1))
    return np.load(DATA_ROOT / "test" / "lr" / f"{component}_interp" / f"{frame_name}.npy")


def _load_sparse_mask(frame_name: str) -> np.ndarray | None:
    path = DATA_ROOT / "test" / "lr" / "mask_observed" / f"{frame_name}.npy"
    if not path.exists():
        return None
    return np.load(path).astype(bool)


def _load_prediction_dir_frame(model: PredictionDirModel, frame_name: str, component: str) -> np.ndarray | None:
    path = model.prediction_dir / f"{frame_name}_sr.npy"
    if not path.exists():
        return None
    return _component_from_xyz(np.load(path), component)


def _smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def radial_error_spectrum(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    remove_mean: bool = True,
    smooth: int = 3,
    k_max: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return radial 2D error-energy spectrum.

    The plotted wavenumber is an integer radial bin computed from 2D FFT
    frequencies. This is more appropriate for Bohai's 200x150 fields than the
    old single-axis spectrum used for square RBC/ERA5 grids.
    """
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
    spectrum = _smooth_1d(spectrum, smooth)
    return np.arange(k_max + 1), spectrum


def _select_sample_models(model_names: str) -> list[SampleModel]:
    if model_names == "all":
        wanted = {m.slug for m in SAMPLE_MODELS}
    else:
        wanted = set(_parse_csv_list(model_names))
    selected = [m for m in SAMPLE_MODELS if m.slug in wanted]
    missing = sorted(wanted - {m.slug for m in selected})
    if missing:
        raise ValueError(f"Unknown sample model slug(s): {missing}")
    return selected


def _collect_curves_from_sample_npz(
    frame_name: str,
    sample_index: int,
    component: str,
    sample_models: list[SampleModel],
    *,
    include_sparse: bool,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, dict]]]:
    base_npz = _load_test_samples(_first_available_sample_npz(sample_models))
    lr = base_npz["lr"][sample_index]
    target = _component_from_xyz(base_npz["hr"][sample_index], component)

    curves: dict[str, tuple[np.ndarray, dict]] = {}
    curves["Interp"] = (
        _interp_from_lr(lr, component),
        dict(color="#222222", linestyle="--", linewidth=2.2),
    )
    if include_sparse:
        curves["Sparse observed"] = (
            _sparse_from_lr(lr, component),
            dict(color="#777777", linestyle=":", linewidth=1.8),
        )

    for model in sample_models:
        if not model.path.exists():
            print(f"[skip] missing {model.path}")
            continue
        data = _load_test_samples(model.path)
        if sample_index >= data["sr"].shape[0]:
            print(f"[skip] {model.label}: sample_index {sample_index} out of range")
            continue
        curves[model.label] = (
            _component_from_xyz(data["sr"][sample_index], component),
            dict(color=model.color, linestyle=model.linestyle, linewidth=model.linewidth),
        )

    # Full-prediction models such as ResShift can join the same frame.
    for model in PREDICTION_DIR_MODELS:
        pred = _load_prediction_dir_frame(model, frame_name, component)
        if pred is None:
            print(f"[skip] {model.label}: missing {frame_name}_sr.npy")
            continue
        curves[model.label] = (
            pred,
            dict(color=model.color, linestyle=model.linestyle, linewidth=model.linewidth),
        )
    return target, curves


def _collect_curves_from_frame(
    frame_name: str,
    component: str,
    *,
    include_sparse: bool,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, dict]]]:
    target = _load_hr_from_data_root(frame_name, component)
    curves: dict[str, tuple[np.ndarray, dict]] = {
        "Interp": (
            _load_interp_from_data_root(frame_name, component),
            dict(color="#222222", linestyle="--", linewidth=2.2),
        )
    }
    if include_sparse:
        # Sparse magnitude is not useful without values for all components, but
        # the data root has all sparse channels, so it can still be shown.
        if component == "magnitude":
            parts = [
                np.load(DATA_ROOT / "test" / "lr" / f"{name}_sparse" / f"{frame_name}.npy")
                for name in ("Vx", "Vy", "Vz")
            ]
            sparse = np.sqrt(np.sum(np.square(np.stack(parts, axis=-1)), axis=-1))
        else:
            sparse = np.load(DATA_ROOT / "test" / "lr" / f"{component}_sparse" / f"{frame_name}.npy")
        curves["Sparse observed"] = (
            sparse,
            dict(color="#777777", linestyle=":", linewidth=1.8),
        )

    for model in PREDICTION_DIR_MODELS:
        pred = _load_prediction_dir_frame(model, frame_name, component)
        if pred is None:
            print(f"[skip] {model.label}: missing {frame_name}_sr.npy")
            continue
        curves[model.label] = (
            pred,
            dict(color=model.color, linestyle=model.linestyle, linewidth=model.linewidth),
        )
    return target, curves


def plot_spectrum(
    *,
    frame_name: str,
    component: str,
    target: np.ndarray,
    curves: dict[str, tuple[np.ndarray, dict]],
    out_dir: Path,
    k_max: int,
    lr_nyquist: float,
    mid_boundary: float,
    smooth: int,
    dpi: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    spectra: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
    for label, (pred, style) in curves.items():
        k, e = radial_error_spectrum(pred, target, smooth=smooth, k_max=k_max)
        spectra[label] = (k, e, style)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.linewidth": 1.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    eps = 1e-18
    for label, (k, e, style) in spectra.items():
        mask = k >= 1
        ax.semilogy(k[mask], np.maximum(e[mask], eps), label=label, **style)

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for value, label in [
        (lr_nyquist, f"Sparse-grid Nyquist\n(k={lr_nyquist:g})"),
        (mid_boundary, f"k={mid_boundary:g}"),
    ]:
        ax.axvline(value, color="#666666", linestyle="--", linewidth=0.95, alpha=0.72)
        ax.text(value + 0.7, 0.98, label, transform=trans, fontsize=7.0, color="#555555", va="top")

    band_centers = [
        (lr_nyquist / 2.0, "Observable band"),
        ((lr_nyquist + mid_boundary) / 2.0, "Mid band"),
        ((mid_boundary + k_max) / 2.0, "High-k band"),
    ]
    for x, label in band_centers:
        ax.text(x, 0.035, label, transform=trans, fontsize=7.2, color="#777777", ha="center")

    ax.set_xlabel("Radial wavenumber k", fontsize=10.5, labelpad=6)
    ax.set_ylabel("Error energy spectrum", fontsize=10.5, labelpad=6)
    ax.set_title(f"Bohai {component} error spectrum - {frame_name}", fontsize=11.0, pad=8)
    ax.set_xlim(1, k_max)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax.grid(True, which="major", color="#999999", alpha=0.22, linewidth=0.7)
    ax.grid(True, which="minor", color="#999999", alpha=0.10, linewidth=0.45)
    ax.legend(
        loc="upper right",
        fontsize=7.0,
        ncol=2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
        borderpad=0.55,
        labelspacing=0.35,
        columnspacing=0.9,
    )

    png_path = out_dir / f"spectrum_{component}_{frame_name}.png"
    fig.tight_layout(pad=0.6)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    csv_path = out_dir / f"spectrum_{component}_{frame_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "component", "model", "k", "error_energy"])
        for label, (k, e, _style) in spectra.items():
            for kk, ee in zip(k, e):
                writer.writerow([frame_name, component, label, int(kk), float(ee)])

    print(f"[saved] {png_path}")
    print(f"[saved] {csv_path}")
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frame",
        default=None,
        help="Frame name like S1_TTTZ_000050. If omitted, it is inferred from test_samples.npz.",
    )
    parser.add_argument("--sample-index", type=int, default=0, help="Index inside baseline test_samples.npz.")
    parser.add_argument(
        "--components",
        default="Vz,magnitude",
        help="Comma-separated components: Vx,Vy,Vz,magnitude.",
    )
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated baseline slugs, or 'all'. Example: m2no2d,swinir,edsr,fno2d",
    )
    parser.add_argument("--include-sparse", action="store_true", help="Also plot sparse observed values.")
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--k-max", type=int, default=75, help="Max radial wavenumber to plot.")
    parser.add_argument(
        "--lr-nyquist",
        type=float,
        default=37.5,
        help="Sparse grid Nyquist marker. Default assumes 2x sampling on min dimension 150.",
    )
    parser.add_argument("--mid-boundary", type=float, default=56.25, help="Mid/high-k separator marker.")
    parser.add_argument("--smooth", type=int, default=3, help="Moving-average window over radial bins.")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--frame-only",
        action="store_true",
        help="Use only data-root HR/interp plus full prediction folders; skip test_samples.npz baselines.",
    )
    args = parser.parse_args()

    components = _parse_csv_list(args.components)
    if not components:
        raise ValueError("At least one component is required.")

    sample_models = _select_sample_models(args.models)
    if args.frame is None:
        sample_npz = _load_test_samples(_first_available_sample_npz(sample_models))
        base_name = _as_string(sample_npz["filename"])
        frame_name = _offset_frame_name(base_name, args.sample_index)
    else:
        frame_name = args.frame

    generated = []
    for component in components:
        if args.frame_only:
            target, curves = _collect_curves_from_frame(
                frame_name,
                component,
                include_sparse=args.include_sparse,
            )
        else:
            target, curves = _collect_curves_from_sample_npz(
                frame_name,
                args.sample_index,
                component,
                sample_models,
                include_sparse=args.include_sparse,
            )
        out = plot_spectrum(
            frame_name=frame_name,
            component=component,
            target=target,
            curves=curves,
            out_dir=args.out_dir,
            k_max=args.k_max,
            lr_nyquist=args.lr_nyquist,
            mid_boundary=args.mid_boundary,
            smooth=args.smooth,
            dpi=args.dpi,
        )
        generated.append(out)

    print("\nGenerated figures:")
    for path in generated:
        print(f"  {path}")


if __name__ == "__main__":
    main()
