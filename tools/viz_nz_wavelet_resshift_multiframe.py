#!/usr/bin/env python3
"""Visualize physical-space SR predictions over multiple frames."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
sys.path.insert(0, str(TRAINING_DIR))

from trainers import _trainer_dict  # noqa: E402
from utils.helper import load_config, set_seed  # noqa: E402


def correlation(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if prediction.std() < 1e-12 or target.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(prediction, target)[0, 1])


def frame_metrics(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((prediction - target) ** 2)))
    data_range = float(target.max() - target.min())
    psnr = (
        float(20.0 * np.log10(data_range / rmse))
        if rmse > 0.0 and data_range > 0.0
        else float("inf")
    )
    return {
        "corr": correlation(prediction, target),
        "psnr": psnr,
        "rmse": rmse,
    }


def build_trainer(run_dir, checkpoint_path, device):
    args = load_config({"config": str(run_dir / "config.yaml")})
    args["mode"] = "predict"
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = str(run_dir)
    args["train"]["cuda"] = True
    args["train"]["device"] = device
    args.setdefault("log", {})["log_dir"] = str(run_dir)
    set_seed(args["train"].get("seed", 42))

    trainer = _trainer_dict[args["model"]["name"]](args)
    trainer.load_model(str(checkpoint_path))
    trainer.model.eval()
    if hasattr(trainer, "base_diffusion"):
        original_sample_loop = trainer.base_diffusion.p_sample_loop

        def quiet_sample_loop(*sample_args, **sample_kwargs):
            sample_kwargs["progress"] = False
            return original_sample_loop(*sample_args, **sample_kwargs)

        trainer.base_diffusion.p_sample_loop = quiet_sample_loop
    model_name = str(args["model"]["name"])
    model_label = {
        "WaveletResshift": "Wavelet-ResShift V3",
        "SwinIR": "SwinIR",
        "Resshift": "ResShift",
        "UNet2d": "UNet2D",
        "EDSR": "EDSR",
        "FNO2D": "FNO2D-highmodes",
    }.get(model_name, model_name)
    return trainer, model_label


def parse_frames(raw_frames):
    frames = [int(value.strip()) for value in raw_frames.split(",") if value.strip()]
    if not frames:
        raise ValueError("At least one frame is required")
    return frames


def resolve_sample_indices(dataset, case_name, frames):
    if dataset.filenames is None:
        raise RuntimeError("The test dataset does not expose filenames")
    filename_to_index = {str(name): index for index, name in enumerate(dataset.filenames)}
    names = [f"{case_name}_{frame:06d}" for frame in frames]
    missing = [name for name in names if name not in filename_to_index]
    if missing:
        raise ValueError(f"Frames not found in the test split: {missing}")
    return names, [filename_to_index[name] for name in names]


def upsample_bicubic(lr, target_shape):
    factors = (target_shape[0] / lr.shape[0], target_shape[1] / lr.shape[1])
    result = zoom(lr, factors, order=3, mode="nearest", prefilter=True)
    return result[: target_shape[0], : target_shape[1]]


def plot_component(
    output_path,
    case_name,
    component,
    frames,
    results,
    metrics,
    model_label,
):
    row_count = len(frames)
    fig, axes = plt.subplots(
        row_count,
        4,
        figsize=(17.5, 3.25 * row_count),
        constrained_layout=True,
        squeeze=False,
    )

    for row, (frame, result, metric) in enumerate(zip(frames, results, metrics)):
        channel = result["channel"]
        lr = result["lr"][..., channel]
        sr = result["sr"][..., channel]
        hr = result["hr"][..., channel]
        lr_up = upsample_bicubic(lr, hr.shape)
        error = np.abs(sr - hr)

        wave_limit = float(np.percentile(np.abs(hr), 99.5)) or 1e-12
        error_limit = float(np.percentile(error, 99.5)) or 1e-12
        panels = (
            (lr_up, "seismic", -wave_limit, wave_limit),
            (sr, "seismic", -wave_limit, wave_limit),
            (hr, "seismic", -wave_limit, wave_limit),
            (error, "afmhot", 0.0, error_limit),
        )

        for column, (image, cmap, vmin, vmax) in enumerate(panels):
            axis = axes[row, column]
            artist = axis.imshow(
                image,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                origin="lower",
                interpolation="antialiased",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            fig.colorbar(artist, ax=axis, fraction=0.046, pad=0.025)

        axes[row, 0].set_title(f"[t={frame:06d}] LR (bicubic up)", fontsize=11)
        axes[row, 1].set_title(
            f"[t={frame:06d}] {model_label}\n"
            f"Corr={metric['corr']:.3f}  PSNR={metric['psnr']:.2f} dB  "
            f"RMSE={metric['rmse']:.2e}",
            fontsize=10,
        )
        axes[row, 2].set_title(f"[t={frame:06d}] HR (truth)", fontsize=11)
        axes[row, 3].set_title(f"[t={frame:06d}] |error|", fontsize=11)

    fig.suptitle(
        f"{case_name} - {component} - {model_label} 4x SR (best checkpoint)",
        fontsize=15,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best_model.pth")
    parser.add_argument("--case", default="S1.ABAZ")
    parser.add_argument("--frames", default="4,8,41,57,63,77")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    cli = parser.parse_args()

    run_dir = Path(cli.run).resolve()
    checkpoint_path = Path(cli.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = run_dir / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    output_dir = (
        Path(cli.output_dir).resolve()
        if cli.output_dir
        else run_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = parse_frames(cli.frames)
    trainer, model_label = build_trainer(run_dir, checkpoint_path, cli.device)
    dataset = trainer.test_loader.dataset
    filenames, indices = resolve_sample_indices(dataset, cli.case, frames)
    components = [str(name) for name in dataset.dyn_vars]

    results = []
    with torch.no_grad():
        for position, (filename, index) in enumerate(zip(filenames, indices), start=1):
            print(f"[{position}/{len(indices)}] reconstructing {filename}", flush=True)
            results.append(trainer._reconstruct_full_image(index))

    payload = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "model": model_label,
        "case": cli.case,
        "frames": frames,
        "sample_indices": indices,
        "components": {},
    }
    for channel, component in enumerate(components):
        component_metrics = []
        component_results = []
        for result in results:
            metric = frame_metrics(result["sr"][..., channel], result["hr"][..., channel])
            component_metrics.append(metric)
            component_results.append({**result, "channel": channel})

        output_path = output_dir / f"multiframe_{cli.case}_{component}_seismic.png"
        plot_component(
            output_path,
            cli.case,
            component,
            frames,
            component_results,
            component_metrics,
            model_label,
        )
        payload["components"][component] = component_metrics
        print(f"saved: {output_path}", flush=True)

    metrics_path = output_dir / f"multiframe_{cli.case}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    print(f"saved: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
