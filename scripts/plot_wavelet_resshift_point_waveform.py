#!/usr/bin/env python3
"""Plot a fixed-grid-point waveform and spectrum from Wavelet-ResShift output.

The script reconstructs complete HR frames with the project's existing V5
trainer, samples one HR-grid point, and compares the model with HR truth and
bicubic-upsampled LR data. It supports both the available GPU and a CPU
fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
from scipy.ndimage import zoom
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "wavelet_resshift"))

from trainers import _trainer_dict  # noqa: E402
from utils.helper import load_config, set_seed  # noqa: E402


DEFAULT_RUN = "outputs/wavelet_resshift"

TIME_LEGEND_POSITION = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.97),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract and plot one Wavelet-ResShift point waveform."
    )
    parser.add_argument("--run", default=DEFAULT_RUN, help="training run directory")
    parser.add_argument("--checkpoint", default="best_model.pth")
    parser.add_argument("--case", default="S1.HNCZ")
    parser.add_argument("--component", default="Vx")
    parser.add_argument("--row", type=int, default=100, help="HR row index")
    parser.add_argument("--col", type=int, default=74, help="HR column index")
    parser.add_argument("--start-frame", type=int, default=5)
    parser.add_argument("--end-frame", type=int, default=59)
    parser.add_argument(
        "--time-step", type=float, default=4.0, help="seconds represented by one frame"
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="inference device, for example cuda:0 or cpu",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "figures"),
        help="directory for PNG/CSV/NPZ/JSON outputs",
    )
    parser.add_argument(
        "--replot-from",
        help="saved point-waveform NPZ; skip model loading and inference",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="output raster resolution in dots per inch",
    )
    return parser.parse_args()


def _device_is_cpu(device_name: str) -> bool:
    return str(device_name).strip().lower() in {"cpu", "-1"}


def _cuda_index(device_name: str) -> int:
    value = str(device_name).strip().lower()
    if value == "cuda":
        return 0
    if value.startswith("cuda:"):
        return int(value.split(":", 1)[1])
    return int(value)


def build_trainer(run_dir: Path, checkpoint_path: Path, device_name: str):
    """Build the existing trainer for one selected device without DDP."""
    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run config does not exist: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    print(f"loading config: {config_path}", flush=True)
    args = load_config({"config": str(config_path)})
    args["mode"] = "predict"
    args.setdefault("train", {})["distribute"] = False
    args["train"]["load_ckpt"] = False
    requested_cpu = _device_is_cpu(device_name)
    if requested_cpu:
        args["train"]["cuda"] = False
        args["train"]["use_amp"] = False
        args["train"]["device"] = 0
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {device_name!r}, but CUDA is unavailable. Use --device cpu."
            )
        gpu_index = _cuda_index(device_name)
        if gpu_index < 0 or gpu_index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {gpu_index} is outside [0, {torch.cuda.device_count()})"
            )
        torch.cuda.set_device(gpu_index)
        args["train"]["cuda"] = True
        args["train"]["use_amp"] = True
        args["train"]["device"] = gpu_index
    args["train"]["saving_path"] = str(run_dir)
    args.setdefault("data", {})["num_workers"] = 0
    args.setdefault("log", {})["log_dir"] = str(run_dir)
    set_seed(args["train"].get("seed", args["train"].get("random_seed", 42)))

    trainer_cls = _trainer_dict[args["model"]["name"]]
    print(
        f"building trainer {args['model']['name']} and loading dataset ({device_name})",
        flush=True,
    )
    trainer = trainer_cls(args)
    print("trainer and dataset ready", flush=True)

    # BaseTrainer selects CUDA whenever it is available, even when the config's
    # `cuda` flag is false. Move the already-built model explicitly for a true
    # CPU request so this script remains deterministic on mixed environments.
    if requested_cpu:
        trainer.device = torch.device("cpu")
        trainer.model.to(trainer.device)
        for name in ("mask_hr", "mask_lr"):
            mask = getattr(trainer, name, None)
            if mask is not None:
                setattr(trainer, name, mask.to(trainer.device))

    print(f"loading checkpoint: {checkpoint_path}", flush=True)
    trainer.load_model(str(checkpoint_path))
    print("checkpoint loaded", flush=True)
    trainer.model.eval()
    if hasattr(trainer, "base_diffusion"):
        original_sample_loop = trainer.base_diffusion.p_sample_loop

        def quiet_sample_loop(*sample_args, **sample_kwargs):
            sample_kwargs["progress"] = False
            return original_sample_loop(*sample_args, **sample_kwargs)

        trainer.base_diffusion.p_sample_loop = quiet_sample_loop
    return trainer


def resolve_sample_indices(dataset, case_name: str, start_frame: int, end_frame: int):
    if start_frame > end_frame:
        raise ValueError("--start-frame must be <= --end-frame")
    filenames = getattr(dataset, "filenames", None)
    if filenames is None:
        raise RuntimeError("The test dataset does not expose filenames")
    filename_to_index = {str(name): index for index, name in enumerate(filenames)}
    frames = list(range(start_frame, end_frame + 1))
    names = [f"{case_name}_{frame:06d}" for frame in frames]
    missing = [name for name in names if name not in filename_to_index]
    if missing:
        raise ValueError(f"Frames not found in the test split: {missing}")
    return frames, names, [filename_to_index[name] for name in names]


def upsample_bicubic(lr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Upsample an LR field and force exact target dimensions."""
    factors = (target_shape[0] / lr.shape[0], target_shape[1] / lr.shape[1])
    result = zoom(lr, factors, order=3, mode="nearest", prefilter=True)
    result = result[: target_shape[0], : target_shape[1]]
    if result.shape != target_shape:
        padded = np.empty(target_shape, dtype=result.dtype)
        padded[: result.shape[0], : result.shape[1]] = result
        if result.shape[0] < target_shape[0]:
            padded[result.shape[0] :, : result.shape[1]] = result[-1:, :]
        if result.shape[1] < target_shape[1]:
            padded[:, result.shape[1] :] = padded[:, result.shape[1] - 1 : result.shape[1]]
        result = padded
    return result


def _coord_at(grid, row: int, col: int):
    if grid is None:
        return None
    array = np.asarray(grid)
    if array.ndim == 1:
        if row < array.shape[0]:
            return float(array[row])
        if col < array.shape[0]:
            return float(array[col])
        return None
    if array.ndim >= 2 and row < array.shape[0] and col < array.shape[1]:
        return float(array[row, col])
    return None


def single_sided_fft(signal: np.ndarray, time_step: float):
    centered = np.asarray(signal, dtype=np.float64) - float(np.mean(signal))
    frequency = np.fft.rfftfreq(centered.size, d=time_step)
    amplitude = np.abs(np.fft.rfft(centered)) * (2.0 / centered.size)
    amplitude[0] *= 0.5
    if centered.size % 2 == 0:
        amplitude[-1] *= 0.5
    return frequency, amplitude


def _finite(name: str, values: np.ndarray):
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")


def sequence_span_seconds(time_s: np.ndarray) -> float:
    """Return the plotted sequence span from its first to last sample."""
    values = np.asarray(time_s, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("time_s must be a non-empty 1D array")
    _finite("time_s", values)
    span = float(values[-1] - values[0])
    if span < 0.0:
        raise ValueError("time_s must be ordered from first to last sample")
    return span


def load_saved_point_data(
    path: Path,
    row: int | None = None,
    col: int | None = None,
    time_step: float = 4.0,
) -> dict[str, object]:
    """Load and validate arrays needed to redraw a point-waveform figure."""
    required = {
        "frames",
        "time_s",
        "hr_truth",
        "wavelet_resshift",
        "lr_bicubic",
        "frequency_hz",
        "fft_hr_truth",
        "fft_wavelet_resshift",
        "fft_lr_bicubic",
    }
    with np.load(path) as saved:
        if "points" in saved.files:
            scan_required = {
                "points",
                "frames",
                "time_s",
                "hr_truth",
                "wavelet_resshift",
                "lr_bicubic",
            }
            missing = sorted(scan_required.difference(saved.files))
            if missing:
                raise ValueError(f"Candidate scan NPZ is missing arrays: {missing}")
            points = np.asarray(saved["points"])
            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError("points must have shape [num_points, 2]")
            if row is None or col is None:
                raise ValueError("row and col are required for candidate scan NPZ files")
            matches = np.flatnonzero(
                (points[:, 0] == row) & (points[:, 1] == col)
            )
            if matches.size != 1:
                raise ValueError(
                    f"Candidate point ({row}, {col}) matched {matches.size} entries"
                )
            point_index = int(matches[0])
            frames = np.asarray(saved["frames"]).copy()
            time_s = np.asarray(saved["time_s"]).copy()
            series = {
                "hr": np.asarray(saved["hr_truth"])[:, point_index].copy(),
                "wavelet_resshift": np.asarray(saved["wavelet_resshift"])[
                    :, point_index
                ].copy(),
                "lr_bicubic": np.asarray(saved["lr_bicubic"])[
                    :, point_index
                ].copy(),
            }
            frequency, hr_fft = single_sided_fft(series["hr"], time_step)
            _, sr_fft = single_sided_fft(series["wavelet_resshift"], time_step)
            _, lr_fft = single_sided_fft(series["lr_bicubic"], time_step)
            spectra = {
                "hr": hr_fft,
                "wavelet_resshift": sr_fft,
                "lr_bicubic": lr_fft,
            }
        else:
            missing = sorted(required.difference(saved.files))
            if missing:
                raise ValueError(f"Saved waveform NPZ is missing arrays: {missing}")
            arrays = {name: np.asarray(saved[name]).copy() for name in required}
            frames = arrays["frames"]
            time_s = arrays["time_s"]
            frequency = arrays["frequency_hz"]
            series = {
                "hr": arrays["hr_truth"],
                "wavelet_resshift": arrays["wavelet_resshift"],
                "lr_bicubic": arrays["lr_bicubic"],
            }
            spectra = {
                "hr": arrays["fft_hr_truth"],
                "wavelet_resshift": arrays["fft_wavelet_resshift"],
                "lr_bicubic": arrays["fft_lr_bicubic"],
            }

    if frames.ndim != 1 or time_s.ndim != 1 or frames.size != time_s.size:
        raise ValueError("frames and time_s must be equal-length 1D arrays")
    if frequency.ndim != 1:
        raise ValueError("frequency_hz must be a 1D array")
    for name, values in series.items():
        if values.ndim != 1 or values.size != time_s.size:
            raise ValueError(f"{name} must match the time_s array")
        _finite(name, values)
    for name, values in spectra.items():
        if values.ndim != 1 or values.size != frequency.size:
            raise ValueError(f"FFT {name} must match the frequency_hz array")
        _finite(f"FFT {name}", values)
    _finite("time_s", time_s)
    _finite("frequency_hz", frequency)

    return {
        "frames": frames,
        "time_s": time_s,
        "series": series,
        "frequency": frequency,
        "spectra": spectra,
    }


def replot_saved_waveform(cli) -> None:
    source_npz = Path(cli.replot_from).expanduser().resolve()
    if not source_npz.is_file():
        raise FileNotFoundError(f"Saved waveform NPZ does not exist: {source_npz}")
    loaded = load_saved_point_data(
        source_npz, row=cli.row, col=cli.col, time_step=cli.time_step
    )
    output_dir = Path(cli.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cli.case}_{cli.component}_point_waveform"
    output_png = output_dir / f"{stem}.png"
    output_json = output_dir / f"{stem}.json"

    plot_waveform(
        output_png,
        cli.case,
        cli.component,
        cli.row,
        cli.col,
        loaded["time_s"],
        sequence_span_seconds(loaded["time_s"]),
        loaded["series"],
        loaded["frequency"],
        loaded["spectra"],
        dpi=cli.dpi,
    )

    source_json = source_npz.with_suffix(".json")
    if source_json.is_file():
        metadata = json.loads(source_json.read_text(encoding="utf-8"))
    else:
        metadata = {}
    metadata.pop("input_duration_s", None)
    frames = np.asarray(loaded["frames"])
    time_s = np.asarray(loaded["time_s"])
    metadata.update(
        {
            "case": cli.case,
            "component": cli.component,
            "point": {"row": cli.row, "col": cli.col},
            "frames": {
                "start": int(frames[0]),
                "end": int(frames[-1]),
                "count": int(frames.size),
            },
            "time_step_s_per_frame": (
                float(time_s[1] - time_s[0]) if time_s.size > 1 else cli.time_step
            ),
            "sequence_span_s": sequence_span_seconds(time_s),
            "replot_source_npz": str(source_npz),
        }
    )
    files = dict(metadata.get("files", {}))
    files["png"] = str(output_png)
    files["npz"] = str(source_npz)
    metadata["files"] = files
    output_json.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"replotted: {output_png}", flush=True)
    print(f"updated: {output_json}", flush=True)


def _reference_font_family() -> str:
    """Use the Arial family from the reference figure, with portable fallbacks."""
    for family in ("Arial", "Arimo", "Liberation Sans", "Nimbus Sans"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    return "DejaVu Sans"


def plot_waveform(
    output_path: Path,
    case_name: str,
    component: str,
    row: int,
    col: int,
    time_s: np.ndarray,
    sequence_span_s: float,
    series: dict[str, np.ndarray],
    frequency: np.ndarray,
    spectra: dict[str, np.ndarray],
    dpi: int = 180,
):
    display_scale = 1000.0  # Stored velocity is m/s; the reference uses mm/s.
    colors = {
        "hr": "#0000FF",
        "wavelet_resshift": "#FF0000",
        "lr_bicubic": "#7F7F7F",
    }
    line_alpha = {
        "hr": 1.0,
        "wavelet_resshift": 1.0,
        "lr_bicubic": 0.8,
    }
    labels = {
        "hr": "HR truth",
        "wavelet_resshift": "Wavelet-ResShift",
        "lr_bicubic": "LR bicubic",
    }
    font_family = _reference_font_family()
    style = {
        "font.family": font_family,
        # The PDF stores 6/8 pt text and 0.5 pt strokes, but the supplied
        # reference is a downscaled raster. These display sizes preserve its
        # apparent weight at normal report/screen resolution.
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 8,
    }
    component_label = component[-1].upper()
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(8.2, 3.4),
            constrained_layout=True,
        )
        ax_time, ax_freq = axes
        time_handles = {}
        frequency_handles = {}
        for key in ("lr_bicubic", "hr", "wavelet_resshift"):
            is_baseline = key == "lr_bicubic"
            time_handles[key] = ax_time.plot(
                time_s,
                np.asarray(series[key]) * display_scale,
                color=colors[key],
                linewidth=0.75 if is_baseline else 0.95,
                linestyle="--" if is_baseline else "-",
                alpha=line_alpha[key],
                zorder=1 if is_baseline else 2,
                label=labels[key],
            )[0]
            frequency_handles[key] = ax_freq.plot(
                frequency,
                np.asarray(spectra[key]) * display_scale,
                color=colors[key],
                linewidth=0.75 if is_baseline else 0.95,
                linestyle="--" if is_baseline else "-",
                alpha=line_alpha[key],
                zorder=1 if is_baseline else 2,
                label=labels[key],
            )[0]

        legend_order = ("hr", "wavelet_resshift", "lr_bicubic")
        legend_kwargs = {
            "frameon": False,
            "handlelength": 2.2,
            "handletextpad": 0.5,
            "labelspacing": 0.25,
            "borderaxespad": 0.45,
        }

        ax_time.set_title("(a) Time-domain waveform")
        ax_time.set_xlabel("Time (s)")
        ax_time.set_ylabel(f"Velocity {component_label} (mm/s)")
        ax_time.grid(False)
        ax_time.legend(
            [time_handles[key] for key in legend_order],
            [labels[key] for key in legend_order],
            **TIME_LEGEND_POSITION,
            prop={"family": font_family, "size": 8},
            **legend_kwargs,
        )
        ax_time.text(
            0.98,
            0.96,
            f"Sequence span: {sequence_span_s:.0f} s",
            transform=ax_time.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            family=font_family,
        )

        ax_freq.set_title("(b) One-sided FFT amplitude")
        ax_freq.set_xlabel("Frequency (Hz)")
        ax_freq.set_ylabel(f"Amplitude {component_label} (mm/s)")
        ax_freq.grid(False)
        ax_freq.legend(
            [frequency_handles[key] for key in legend_order],
            [labels[key] for key in legend_order],
            loc="upper left",
            prop={"family": font_family, "size": 8},
            **legend_kwargs,
        )
        ax_freq.set_xlim(left=0.0)
        ax_freq.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax_freq.yaxis.set_major_locator(MultipleLocator(0.5))
        ax_freq.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

        for axis in axes:
            for spine in axis.spines.values():
                spine.set_color("black")
                spine.set_linewidth(0.7)

        fig.suptitle(
            f"{case_name} Station: Velocity {component_label}"
            f" | HR point (row={row}, col={col})",
            fontsize=10.5,
            fontweight="bold",
            family=font_family,
        )
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main():
    cli = parse_args()
    if cli.time_step <= 0.0:
        raise ValueError("--time-step must be positive")
    if cli.dpi <= 0:
        raise ValueError("--dpi must be positive")
    if cli.replot_from:
        replot_saved_waveform(cli)
        return

    run_dir = Path(cli.run).expanduser().resolve()
    checkpoint_path = Path(cli.checkpoint).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = run_dir / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    output_dir = Path(cli.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(run_dir, checkpoint_path, cli.device)
    dataset = trainer.test_loader.dataset
    components = [str(name) for name in dataset.dyn_vars]
    if cli.component not in components:
        raise ValueError(f"Unknown component {cli.component!r}; choose from {components}")
    channel = components.index(cli.component)
    if not hasattr(dataset, "y") or not hasattr(dataset, "x"):
        raise RuntimeError("The test dataset does not expose full-image x/y arrays")
    hr_shape = tuple(int(value) for value in dataset.y.shape[1:3])
    if not (0 <= cli.row < hr_shape[0] and 0 <= cli.col < hr_shape[1]):
        raise IndexError(f"HR point ({cli.row}, {cli.col}) is outside {hr_shape}")

    frames, filenames, indices = resolve_sample_indices(
        dataset, cli.case, cli.start_frame, cli.end_frame
    )
    print(
        f"{str(trainer.device).upper()} waveform extraction: "
        f"{cli.case} {cli.component} at (row={cli.row}, col={cli.col}), "
        f"{len(frames)} frames",
        flush=True,
    )

    hr_values = []
    sr_values = []
    bicubic_values = []
    elapsed = []
    with torch.no_grad():
        for position, (frame, filename, index) in enumerate(
            zip(frames, filenames, indices), start=1
        ):
            started = time.perf_counter()
            print(f"[{position}/{len(frames)}] reconstructing {filename}", flush=True)
            result = trainer._reconstruct_full_image(index)
            hr = np.asarray(result["hr"])[..., channel]
            sr = np.asarray(result["sr"])[..., channel]
            lr = np.asarray(result["lr"])[..., channel]
            lr_up = upsample_bicubic(lr, hr.shape)
            if sr.shape != hr.shape:
                raise ValueError(f"SR/HR shape mismatch: {sr.shape} != {hr.shape}")
            hr_values.append(float(hr[cli.row, cli.col]))
            sr_values.append(float(sr[cli.row, cli.col]))
            bicubic_values.append(float(lr_up[cli.row, cli.col]))
            elapsed.append((frame - cli.start_frame) * cli.time_step)
            print(f"    elapsed {time.perf_counter() - started:.2f} s", flush=True)

    time_s = np.asarray(elapsed, dtype=np.float64)
    series = {
        "hr": np.asarray(hr_values, dtype=np.float64),
        "wavelet_resshift": np.asarray(sr_values, dtype=np.float64),
        "lr_bicubic": np.asarray(bicubic_values, dtype=np.float64),
    }
    for name, values in series.items():
        _finite(name, values)
    frequency, hr_fft = single_sided_fft(series["hr"], cli.time_step)
    _, sr_fft = single_sided_fft(series["wavelet_resshift"], cli.time_step)
    _, lr_fft = single_sided_fft(series["lr_bicubic"], cli.time_step)
    spectra = {
        "hr": hr_fft,
        "wavelet_resshift": sr_fft,
        "lr_bicubic": lr_fft,
    }

    stem = f"{cli.case}_{cli.component}_point_waveform"
    output_png = output_dir / f"{stem}.png"
    output_csv = output_dir / f"{stem}.csv"
    output_npz = output_dir / f"{stem}.npz"
    output_json = output_dir / f"{stem}.json"
    plot_waveform(
        output_png,
        cli.case,
        cli.component,
        cli.row,
        cli.col,
        time_s,
        sequence_span_seconds(time_s),
        series,
        frequency,
        spectra,
        dpi=cli.dpi,
    )

    table = np.column_stack(
        [np.asarray(frames, dtype=np.int64), time_s, series["hr"], series["wavelet_resshift"], series["lr_bicubic"]]
    )
    np.savetxt(
        output_csv,
        table,
        delimiter=",",
        header="frame,time_s,hr_truth,wavelet_resshift,lr_bicubic",
        comments="",
    )
    np.savez_compressed(
        output_npz,
        frames=np.asarray(frames, dtype=np.int64),
        time_s=time_s,
        hr_truth=series["hr"],
        wavelet_resshift=series["wavelet_resshift"],
        lr_bicubic=series["lr_bicubic"],
        frequency_hz=frequency,
        fft_hr_truth=spectra["hr"],
        fft_wavelet_resshift=spectra["wavelet_resshift"],
        fft_lr_bicubic=spectra["lr_bicubic"],
    )

    dataset_x = _coord_at(getattr(dataset, "lon_hr", None), cli.row, cli.col)
    dataset_y = _coord_at(getattr(dataset, "lat_hr", None), cli.row, cli.col)
    metadata = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "model": str(trainer.model_args.get("name", "unknown")),
        "device": str(trainer.device),
        "case": cli.case,
        "component": cli.component,
        "channel": channel,
        "hr_shape": list(hr_shape),
        "point": {"row": cli.row, "col": cli.col},
        "coordinate_raw": {"x": dataset_x, "y": dataset_y},
        "coordinate_km": {
            "x": None if dataset_x is None else dataset_x / 1000.0,
            "y": None if dataset_y is None else dataset_y / 1000.0,
            "units": "projected coordinate divided by 1000",
        },
        "frames": {"start": cli.start_frame, "end": cli.end_frame, "count": len(frames)},
        "time_step_s_per_frame": cli.time_step,
        "sequence_span_s": sequence_span_seconds(time_s),
        "time_origin_frame": cli.start_frame,
        "time_definition": "time_s = (frame - start_frame) * time_step_s_per_frame",
        "units": {
            "stored_velocity": "m/s",
            "stored_fft_amplitude": "m/s",
            "plot_velocity": "mm/s",
            "plot_fft_amplitude": "mm/s",
            "plot_scale_from_stored": 1000.0,
        },
        "files": {
            "png": str(output_png),
            "csv": str(output_csv),
            "npz": str(output_npz),
        },
    }
    output_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {output_png}", flush=True)
    print(f"saved: {output_csv}", flush=True)
    print(f"saved: {output_npz}", flush=True)
    print(f"saved: {output_json}", flush=True)


if __name__ == "__main__":
    main()
