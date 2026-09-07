#!/usr/bin/env python3
"""Render the final-model Vy comparison with the established NZ map style.

This script consumes saved one-sample inference caches only.  It deliberately
does not instantiate models or checkpoints, so the paper figure can be
regenerated without CUDA.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plot_wavefield_horizontal_comparisons import (
    DEFAULT_TOPOGRAPHY,
    TEN_MODEL_CACHE_LABELS,
    build_bicubic_cache,
    load_core_renderer,
    render_ten_model_qualitative_figure,
)


OUTPUT_PATH = ROOT / "results/figures/S1.AKFZ_Vy_frame5_ten_model_mapped.png"
WAVELET_CACHE = ROOT / "outputs/wavelet_resshift/test_samples.npz"
FINAL_MODEL_CACHE_PATHS = {
    "EDM": ROOT / "outputs/legacy_baselines/edm/test_samples.npz",
    "FNO": ROOT / "outputs/legacy_baselines/fno/test_samples.npz",
    "UNet": ROOT / "outputs/legacy_baselines/unet/test_samples.npz",
    "EDSR": ROOT / "outputs/baselines/edsr/test_samples.npz",
    "SwinIR": ROOT / "outputs/baselines/swinir/test_samples.npz",
    "MWCNN": ROOT / "outputs/baselines/mwcnn/test_samples.npz",
    "HAT": ROOT / "outputs/baselines/hat/test_samples.npz",
    "DRCT": ROOT / "outputs/baselines/drct/test_samples.npz",
    "Wavelet-ResShift (ours)": WAVELET_CACHE,
}


def _single_frame_cache(path: Path, model_label: str):
    """Load one saved test sample into the common mapped-renderer structure."""
    core = load_core_renderer()
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"saved test sample does not exist: {path}")
    with np.load(path, allow_pickle=False) as payload:
        filename = str(payload["filename"].item())
        sample_index = 0
        lr = np.asarray(payload["lr"][sample_index], dtype=np.float32)
        hr = np.asarray(payload["hr"][sample_index], dtype=np.float32)
        sr = np.asarray(payload["sr"][sample_index], dtype=np.float32)
        components = tuple(str(value) for value in payload["dyn_vars"].tolist())
        result = core.FrameResult(
            frame=int(filename.rsplit("_", maxsplit=1)[-1]),
            lr=lr,
            hr=hr,
            sr=sr,
            lon_lr=np.asarray(payload["lon_lr"], dtype=np.float32),
            lat_lr=np.asarray(payload["lat_lr"], dtype=np.float32),
            lon_hr=np.asarray(payload["lon_hr"], dtype=np.float32),
            lat_hr=np.asarray(payload["lat_hr"], dtype=np.float32),
            components=components,
        )
    core.validate_frame_result(result)
    case_name, _ = filename.rsplit("_", maxsplit=1)
    return core.ModelCache(model_label=model_label, case_name=case_name, results=(result,))


def build_final_model_caches():
    """Load and cross-check the aligned final-model caches, then add Bicubic."""
    learned = tuple(
        _single_frame_cache(path, label)
        for label, path in FINAL_MODEL_CACHE_PATHS.items()
    )
    core = load_core_renderer()
    reference = learned[0].results[0]
    for cache in learned[1:]:
        candidate = cache.results[0]
        for field in ("lr", "hr", "lon_lr", "lat_lr", "lon_hr", "lat_hr"):
            if not np.array_equal(getattr(candidate, field), getattr(reference, field)):
                raise ValueError(
                    f"{field} differs between {learned[0].model_label} and {cache.model_label}"
                )
        if candidate.frame != reference.frame or cache.case_name != learned[0].case_name:
            raise ValueError("saved model caches do not refer to the same test sample")
    bicubic = build_bicubic_cache(learned[0])
    caches = (bicubic, *learned)
    actual_labels = tuple(cache.model_label for cache in caches)
    if actual_labels != TEN_MODEL_CACHE_LABELS:
        raise RuntimeError(f"unexpected final-model cache order: {actual_labels}")
    return caches


def main() -> None:
    caches = build_final_model_caches()
    reference = caches[0].results[0]
    component_index = load_core_renderer().COMPONENTS.index("Vy")
    vmax = float(np.percentile(np.abs(reference.hr[..., component_index]), 99.5))
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError(f"invalid shared Vy scale: {vmax}")
    metadata_path = render_ten_model_qualitative_figure(
        caches=caches,
        component="Vy",
        topography_path=DEFAULT_TOPOGRAPHY,
        output_path=OUTPUT_PATH,
        vmax=vmax,
    )
    print(f"wrote: {OUTPUT_PATH}")
    print(f"wrote: {metadata_path}")


if __name__ == "__main__":
    main()
