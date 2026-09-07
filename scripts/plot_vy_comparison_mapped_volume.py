#!/usr/bin/env python3
"""Render a ten-model mapped Vy candidate from cached full-event volumes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plot_wavefield_horizontal_comparisons import (  # noqa: E402
    DEFAULT_TOPOGRAPHY,
    TEN_MODEL_CACHE_LABELS,
    load_core_renderer,
    render_ten_model_error_figure,
    render_ten_model_qualitative_figure,
)
from scripts.plot_wavefield_model_comparisons import load_model_cache  # noqa: E402


LATEST_VOLUME_DIR = ROOT / "results/metrics/geophysics_latest"
MODERN_VOLUME_DIR = ROOT / "results/metrics/geophysics_modern_20260905"
LR_REFERENCE_CACHE = (
    ROOT / "results/metrics/geophysics/lr_reference_S1.HNCZ_10-20-30-40-50.npz"
)
VOLUME_MODEL_KEYS = (
    "Bicubic",
    "EDM",
    "FNO",
    "U-Net",
    "EDSR",
    "SwinIR",
    "MWCNN",
    "HAT",
    "DRCT",
    "Wavelet-ResShift",
)
DISPLAY_TO_CACHE_LABEL = {
    "Bicubic": "Bicubic",
    "EDM": "EDM",
    "FNO": "FNO",
    "U-Net": "UNet",
    "EDSR": "EDSR",
    "SwinIR": "SwinIR",
    "MWCNN": "MWCNN",
    "HAT": "HAT",
    "DRCT": "DRCT",
    "Wavelet-ResShift": "Wavelet-ResShift (ours)",
}


def _load_lr_reference(case: str, frame: int):
    core = load_core_renderer()
    if case != "S1.HNCZ":
        raise ValueError("the existing native-LR cache currently supports S1.HNCZ only")
    cached = load_model_cache(
        LR_REFERENCE_CACHE,
        expected_frames=(10, 20, 30, 40, 50),
    )
    try:
        result = next(item for item in cached.results if item.frame == frame)
    except StopIteration as error:
        raise ValueError(
            f"frame {frame} is unavailable in native-LR cache {LR_REFERENCE_CACHE}"
        ) from error
    core.validate_frame_result(result)
    return result


def build_volume_caches(case: str, frame: int):
    """Create renderer caches from the latest full-event model volumes."""
    core = load_core_renderer()
    latest_path = LATEST_VOLUME_DIR / f"volume_{case}.npz"
    modern_path = MODERN_VOLUME_DIR / f"volume_{case}.npz"
    if not latest_path.is_file() or not modern_path.is_file():
        raise FileNotFoundError(f"missing full-event volume cache for {case}")
    lr_result = _load_lr_reference(case, frame)
    with np.load(latest_path, allow_pickle=False) as latest, np.load(
        modern_path, allow_pickle=False
    ) as modern:
        matches = np.flatnonzero(np.asarray(latest["frames"]) == frame)
        if matches.size != 1:
            raise ValueError(f"frame {frame} does not occur exactly once in {latest_path}")
        index = int(matches[0])
        hr = np.asarray(latest["HR"][index], dtype=np.float32)
        if not np.array_equal(hr, lr_result.hr):
            raise ValueError("latest volume HR is not identical to the native-LR reference cache")
        for field in ("lon_hr", "lat_hr"):
            if not np.array_equal(np.asarray(latest[field]), getattr(lr_result, field)):
                raise ValueError(f"{field} is not identical to the native-LR reference cache")

        caches = []
        for model_key in VOLUME_MODEL_KEYS:
            source = modern if model_key in {"HAT", "DRCT"} else latest
            field_name = f"model_{model_key}"
            if field_name not in source:
                raise KeyError(f"{field_name} is absent from the selected volume cache")
            result = core.FrameResult(
                frame=frame,
                lr=lr_result.lr.copy(),
                hr=hr.copy(),
                sr=np.asarray(source[field_name][index], dtype=np.float32),
                lon_lr=lr_result.lon_lr.copy(),
                lat_lr=lr_result.lat_lr.copy(),
                lon_hr=lr_result.lon_hr.copy(),
                lat_hr=lr_result.lat_hr.copy(),
                components=lr_result.components,
            )
            core.validate_frame_result(result)
            caches.append(
                core.ModelCache(
                    model_label=DISPLAY_TO_CACHE_LABEL[model_key],
                    case_name=case,
                    results=(result,),
                )
            )
    actual = tuple(cache.model_label for cache in caches)
    if actual != TEN_MODEL_CACHE_LABELS:
        raise RuntimeError(f"unexpected model order: {actual}")
    return tuple(caches)


def pooled_error_cap(caches, component_index: int, percentile: float) -> float:
    """Return one shared error-display scale from all model pixels."""
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    pooled = np.concatenate(
        [
            np.abs(
                cache.results[0].sr[..., component_index]
                - cache.results[0].hr[..., component_index]
            ).ravel()
            for cache in caches
        ]
    )
    cap = float(np.percentile(pooled, percentile))
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError(f"invalid pooled error cap: {cap}")
    return cap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="S1.HNCZ")
    parser.add_argument("--frame", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--error-output",
        type=Path,
        default=None,
        help="Optional path for the corresponding ten-model absolute-error figure.",
    )
    parser.add_argument(
        "--error-cap-percentile",
        type=float,
        default=None,
        help=(
            "Use one pooled error percentile as the shared error colour-scale cap; "
            "for example, 97.5 makes subtle inter-model errors visible."
        ),
    )
    arguments = parser.parse_args()
    output = arguments.output or (
        ROOT
        / "results/figures"
        / f"{arguments.case}_Vy_frame{arguments.frame}_ten_model_mapped_candidate.png"
    )
    caches = build_volume_caches(arguments.case, arguments.frame)
    reference = caches[0].results[0]
    component_index = load_core_renderer().COMPONENTS.index("Vy")
    vmax = float(np.percentile(np.abs(reference.hr[..., component_index]), 99.5))
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError(f"invalid shared Vy scale: {vmax}")
    metadata_path = render_ten_model_qualitative_figure(
        caches=caches,
        component="Vy",
        topography_path=DEFAULT_TOPOGRAPHY,
        output_path=output,
        vmax=vmax,
    )
    print(f"wrote: {output.resolve()}")
    print(f"wrote: {metadata_path}")
    if arguments.error_output is not None:
        error_path = arguments.error_output
        error_cap = None
        if arguments.error_cap_percentile is not None:
            error_cap = pooled_error_cap(
                caches,
                component_index=component_index,
                percentile=arguments.error_cap_percentile,
            )
        error_metadata_path = render_ten_model_error_figure(
            caches=caches,
            component="Vy",
            topography_path=DEFAULT_TOPOGRAPHY,
            output_path=error_path,
            vmax=vmax,
            error_cap=error_cap,
            error_cap_percentile=arguments.error_cap_percentile,
        )
        print(f"wrote: {error_path.resolve()}")
        print(f"wrote: {error_metadata_path}")


if __name__ == "__main__":
    main()
