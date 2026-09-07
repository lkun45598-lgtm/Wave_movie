import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.plot_wavefield_horizontal_comparisons import (
    TEN_MODEL_CACHE_LABELS,
    render_ten_model_error_figure,
)
from scripts.plot_vy_comparison_mapped_cached import FINAL_MODEL_CACHE_PATHS
from scripts.plot_vy_comparison_mapped_volume import VOLUME_MODEL_KEYS
from scripts.plot_vy_comparison_mapped_volume import pooled_error_cap


def test_ten_model_qualitative_layout_uses_all_final_models():
    assert TEN_MODEL_CACHE_LABELS == (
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


def test_ten_model_error_renderer_is_available_for_the_same_model_contract():
    assert callable(render_ten_model_error_figure)


def test_pooled_error_cap_uses_one_shared_percentile_across_models():
    caches = (
        SimpleNamespace(
            results=(
                SimpleNamespace(
                    sr=np.array([[[1.0], [4.0]]]),
                    hr=np.array([[[0.0], [0.0]]]),
                ),
            )
        ),
        SimpleNamespace(
            results=(
                SimpleNamespace(
                    sr=np.array([[[2.0], [8.0]]]),
                    hr=np.array([[[0.0], [0.0]]]),
                ),
            )
        ),
    )

    assert pooled_error_cap(caches, component_index=0, percentile=50.0) == 3.0


def test_cached_vy_manifest_contains_all_learned_final_models():
    assert tuple(FINAL_MODEL_CACHE_PATHS) == TEN_MODEL_CACHE_LABELS[1:]


def test_cached_vy_entrypoint_supports_direct_script_import():
    script = Path(__file__).parents[1] / "scripts/plot_vy_comparison_mapped_cached.py"
    command = (
        "import runpy; "
        f"namespace = runpy.run_path({str(script)!r}); "
        "assert callable(namespace['build_final_model_caches'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", command],
        check=False,
        capture_output=True,
        text=True,
        cwd=script.parent,
    )
    assert result.returncode == 0, result.stderr


def test_volume_vy_manifest_matches_the_ten_model_figure_order():
    assert tuple(VOLUME_MODEL_KEYS) == (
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
