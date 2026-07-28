#!/usr/bin/env python3
"""Analyze wavelet shift sensitivity, conditioning, and cross-band coupling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def shift_without_wrap(array, dy, dx):
    array = np.asarray(array)
    if array.ndim < 2:
        raise ValueError("array must have at least two spatial dimensions")
    dy, dx = int(dy), int(dx)
    height, width = array.shape[-2:]
    result = np.zeros_like(array)
    source_y0, source_y1 = max(0, -dy), min(height, height - dy)
    source_x0, source_x1 = max(0, -dx), min(width, width - dx)
    if source_y1 <= source_y0 or source_x1 <= source_x0:
        return result
    destination_y0, destination_y1 = source_y0 + dy, source_y1 + dy
    destination_x0, destination_x1 = source_x0 + dx, source_x1 + dx
    result[..., destination_y0:destination_y1, destination_x0:destination_x1] = (
        array[..., source_y0:source_y1, source_x0:source_x1]
    )
    return result


def relative_l2(prediction, reference, eps=1e-12):
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.shape != reference.shape:
        raise ValueError("relative L2 inputs must have identical shapes")
    return float(
        np.linalg.norm(prediction - reference)
        / max(float(np.linalg.norm(reference)), eps)
    )


def transform_shift_sensitivity(field, transform, dy, dx):
    shifted_field = shift_without_wrap(field, dy, dx)
    transformed_shifted = transform(shifted_field)
    reference = shift_without_wrap(transform(field), dy, dx)
    return relative_l2(transformed_shifted, reference)


def covariance_condition_number(samples, eps=1e-12):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError("samples must have shape [observations, features]")
    covariance = np.atleast_2d(np.cov(samples, rowvar=False))
    eigenvalues = np.linalg.eigvalsh(covariance)
    return float(eigenvalues[-1] / max(float(eigenvalues[0]), eps))


def off_diagonal_covariance_energy(samples):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError("samples must have shape [observations, features]")
    covariance = np.atleast_2d(np.cov(samples, rowvar=False))
    off_diagonal = covariance - np.diag(np.diag(covariance))
    return float(
        np.linalg.norm(off_diagonal) / max(float(np.linalg.norm(covariance)), 1e-12)
    )


def _as_chw(field):
    field = np.asarray(field, dtype=np.float32)
    if field.ndim == 2:
        return field[None]
    if field.ndim != 3:
        raise ValueError(f"Expected HW/CHW/HWC field, got {field.shape}")
    if field.shape[0] <= 16:
        return field
    if field.shape[-1] <= 16:
        return np.moveaxis(field, -1, 0)
    raise ValueError("Cannot infer channel axis")


def _upsample_coefficients(coefficients, output_shape):
    coefficients = np.asarray(coefficients)
    repeat_y = int(np.ceil(output_shape[0] / coefficients.shape[-2]))
    repeat_x = int(np.ceil(output_shape[1] / coefficients.shape[-1]))
    coefficients = np.repeat(np.repeat(coefficients, repeat_y, -2), repeat_x, -1)
    return coefficients[..., : output_shape[0], : output_shape[1]]


def decimated_wavelet_representation(field, wavelet):
    import pywt

    field = _as_chw(field)
    bands = [[] for _ in range(4)]
    for channel in field:
        approximation, (horizontal, vertical, diagonal) = pywt.dwt2(
            channel,
            wavelet=wavelet,
            mode="symmetric",
        )
        for collection, coefficient in zip(
            bands,
            (approximation, horizontal, vertical, diagonal),
        ):
            collection.append(_upsample_coefficients(coefficient, field.shape[-2:]))
    return np.concatenate([np.stack(band) for band in bands], axis=0)


def dtcwt_representation(field):
    import torch
    from pytorch_wavelets import DTCWTForward

    field = _as_chw(field)
    transform = DTCWTForward(
        J=1,
        biort="near_sym_a",
        qshift="qshift_a",
        mode="symmetric",
    )
    with torch.no_grad():
        lowpass, highpasses = transform(torch.from_numpy(field).unsqueeze(0))
    lowpass = lowpass[0].numpy()
    highpass = highpasses[0][0].numpy()
    # C x orientations x H/2 x W/2 x (real, imaginary) -> feature planes.
    highpass = np.moveaxis(highpass, -1, 2)
    highpass = highpass.reshape(-1, highpass.shape[-2], highpass.shape[-1])
    highpass = _upsample_coefficients(highpass, field.shape[-2:])
    lowpass = _upsample_coefficients(lowpass, field.shape[-2:])
    return np.concatenate((lowpass, highpass), axis=0)


def _load_samples(path, max_samples, seed):
    payload = np.load(path)
    if isinstance(payload, np.lib.npyio.NpzFile):
        key = "hr" if "hr" in payload else payload.files[0]
        samples = payload[key]
    else:
        samples = payload
    if samples.ndim == 3:
        samples = samples[:, None]
    if samples.ndim != 4:
        raise ValueError("Sample file must contain NCHW or NHWC fields")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(samples), size=min(max_samples, len(samples)), replace=False)
    return [_as_chw(samples[index]) for index in sorted(indices.tolist())]


def _feature_observations(representations, max_observations=100_000, seed=42):
    rows = np.concatenate(
        [np.moveaxis(value, 0, -1).reshape(-1, value.shape[0]) for value in representations],
        axis=0,
    )
    if len(rows) > max_observations:
        rng = np.random.default_rng(seed)
        rows = rows[rng.choice(len(rows), max_observations, replace=False)]
    return rows


def _capture_v4_joint_mixer(run_dir, checkpoint, max_activations=8):
    sys.path.insert(0, str(ROOT / "tools"))
    from evaluate_nz_wavelet_resshift import build_trainer

    run_dir = Path(run_dir).resolve()
    checkpoint = Path(checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = run_dir / checkpoint
    trainer, _seed = build_trainer(run_dir, checkpoint.resolve())
    model = trainer._unwrap()
    captured_inputs, captured_outputs = [], []

    def hook(_module, inputs, output):
        if len(captured_inputs) >= max_activations:
            return
        captured_inputs.append(inputs[0].detach().cpu().float().numpy())
        captured_outputs.append(output.detach().cpu().float().numpy())

    handle = model.noisy_joint_mixer.register_forward_hook(hook)
    try:
        with __import__("torch").no_grad():
            trainer._reconstruct_full_image(0)
    finally:
        handle.remove()
    if not captured_inputs:
        raise RuntimeError("V4 joint-mixer hook captured no activations")

    def rows(tensors):
        return np.concatenate(
            [np.moveaxis(tensor, 1, -1).reshape(-1, tensor.shape[1]) for tensor in tensors],
            axis=0,
        )

    input_rows, output_rows = rows(captured_inputs), rows(captured_outputs)
    return {
        "input_off_diagonal_covariance_energy": off_diagonal_covariance_energy(input_rows),
        "output_off_diagonal_covariance_energy": off_diagonal_covariance_energy(output_rows),
        "captured_activations": len(captured_inputs),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-npy", help="NCHW/NHWC .npy or .npz sample file")
    parser.add_argument(
        "--analyses",
        nargs="+",
        choices=("transform", "condition-number", "cross-band"),
        default=("transform", "condition-number"),
    )
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shift", type=int, nargs=2, default=(1, 1), metavar=("DY", "DX"))
    parser.add_argument("--v4-run", help="Optional V4 run for joint-mixer hooks")
    parser.add_argument("--checkpoint", default="best_model.pth")
    parser.add_argument("--output", default="pcwg_representation_analysis.json")
    return parser.parse_args()


def main():
    args = parse_args()
    payload = {"seed": args.seed, "analyses": list(args.analyses)}
    samples = None
    if any(name in args.analyses for name in ("transform", "condition-number")):
        if not args.samples_npy:
            raise ValueError("--samples-npy is required for transform/conditioning analyses")
        samples = _load_samples(args.samples_npy, args.max_samples, args.seed)
        transforms = {
            "haar": lambda field: decimated_wavelet_representation(field, "haar"),
            "bior1.3": lambda field: decimated_wavelet_representation(field, "bior1.3"),
            "dtcwt": dtcwt_representation,
        }
    if "transform" in args.analyses:
        payload["transform_shift_sensitivity"] = {
            name: float(
                np.mean(
                    [
                        transform_shift_sensitivity(
                            sample,
                            transform,
                            dy=args.shift[0],
                            dx=args.shift[1],
                        )
                        for sample in samples
                    ]
                )
            )
            for name, transform in transforms.items()
        }
    if "condition-number" in args.analyses:
        representations = [transforms["haar"](sample) for sample in samples]
        observations = _feature_observations(representations, seed=args.seed)
        standardized = (observations - observations.mean(0)) / observations.std(0).clip(1e-12)
        payload["covariance_condition_number"] = {
            "unstandardized": covariance_condition_number(observations),
            "standardized": covariance_condition_number(standardized),
        }
    if "cross-band" in args.analyses:
        if not args.v4_run:
            raise ValueError("--v4-run is required for cross-band forward-hook analysis")
        payload["cross_band_covariance"] = _capture_v4_joint_mixer(
            args.v4_run,
            args.checkpoint,
        )
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
