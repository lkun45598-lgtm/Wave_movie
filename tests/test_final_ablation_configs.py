from pathlib import Path

import pytest
import yaml

from scripts.generate_final_ablation_configs import build_variants


@pytest.fixture(scope="module")
def variants():
    base = yaml.safe_load(
        Path("configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml").read_text(
            encoding="utf-8"
        )
    )
    return build_variants(base)


def test_generates_the_six_paper_variants(variants):
    assert list(variants) == [
        "final_full",
        "final_vanilla_resshift",
        "final_no_aux",
        "final_uniform_mse",
        "final_no_relative_l2",
        "final_no_physical_l1",
    ]


def test_full_is_the_simplified_reference(variants):
    full = variants["final_full"]
    params = full["resshift"]["model"]["params"]

    assert full["model"]["name"] == "WaveletResshift"
    assert full["resshift"]["model"]["target"] == (
        "models.resshift.models.unet.UNetModelSwinWavelet"
    )
    assert full["data"]["condition_channels"] == ["x_norm", "y_norm", "t_norm"]
    assert full["data"]["train_batchsize"] == 16
    assert full["data"]["eval_batchsize"] == 96
    assert params["lq_channels"] == 15
    assert params["wavelet_aux_channels"] == 3
    assert not any(key.startswith("enable_") for key in params)
    assert not any(key.startswith("wavefront_") for key in params)
    assert "wavefront_v4" not in full
    assert full["wavelet"]["auxiliary_channels"] == [3, 4, 5]
    assert full["wavelet"]["band_weights"] == [1.0, 1.5, 1.5, 1.35]
    assert full["wavelet"]["relative_l2_weight"] == 0.1
    assert full["wavelet"]["pixel_weight"] == 1.0
    assert full["wavelet"]["amplitude_weight"] == 0.0
    assert full["wavelet"]["sobolev_relative_weight"] == 0.0
    assert full["optimize"]["loss"] == {
        "l1": 1.0,
        "gradient_l1": 0.0,
        "fft_hf_l1": 0.0,
    }


@pytest.mark.parametrize(
    ("name", "channels", "indices", "lq_channels"),
    [
        ("final_no_aux", [], [], 12),
    ],
)
def test_conditioning_variants_have_matching_channel_counts(
    variants, name, channels, indices, lq_channels
):
    cfg = variants[name]
    params = cfg["resshift"]["model"]["params"]
    assert cfg["data"]["condition_channels"] == channels
    assert cfg["wavelet"]["auxiliary_channels"] == indices
    assert params["wavelet_aux_channels"] == len(channels)
    assert params["lq_channels"] == lq_channels


def test_each_loss_ablation_changes_only_its_named_loss(variants):
    full_wavelet = variants["final_full"]["wavelet"]

    uniform = variants["final_uniform_mse"]["wavelet"]
    assert uniform["band_weights"] == [1.0, 1.0, 1.0, 1.0]
    assert uniform["relative_l2_weight"] == full_wavelet["relative_l2_weight"]
    assert uniform["pixel_weight"] == full_wavelet["pixel_weight"]

    no_relative = variants["final_no_relative_l2"]["wavelet"]
    assert no_relative["band_weights"] == full_wavelet["band_weights"]
    assert no_relative["relative_l2_weight"] == 0.0
    assert no_relative["pixel_weight"] == full_wavelet["pixel_weight"]

    no_physical = variants["final_no_physical_l1"]["wavelet"]
    assert no_physical["band_weights"] == full_wavelet["band_weights"]
    assert no_physical["relative_l2_weight"] == full_wavelet["relative_l2_weight"]
    assert no_physical["pixel_weight"] == 0.0


def test_vanilla_resshift_has_only_physical_xyz_conditioning(variants):
    spatial = variants["final_vanilla_resshift"]
    params = spatial["resshift"]["model"]["params"]
    assert spatial["model"]["name"] == "Resshift"
    assert spatial["data"]["condition_channels"] == []
    assert spatial["model"]["resshift_lq_channels"] == [0, 1, 2]
    assert spatial["model"]["resshift_diffusion_y_channels"] == [0, 1, 2]
    assert params["in_channels"] == 3
    assert params["out_channels"] == 3
    assert params["lq_channels"] == 3
    assert "wavelet" not in spatial
    assert "wavefront_v4" not in spatial


def test_runner_honors_an_explicit_python_environment():
    runner = Path("scripts/run_ablation.sh").read_text(encoding="utf-8")
    assert 'PYTHON_BIN="${PYTHON_BIN:-python3}"' in runner
    assert '"${PYTHON_BIN}" - ' in runner
    assert '"${PYTHON_BIN}" "${TRAINING_DIR}/main.py"' in runner


def test_final_launchers_do_not_require_unused_source_metadata():
    launchers = [
        Path("scripts/train_wavelet_resshift_v5.sh"),
        Path("scripts/run_ablation.sh"),
        Path("scripts/run_deep_baseline.sh"),
        Path("scripts/run_legacy_baseline.sh"),
    ]
    for launcher in launchers:
        text = launcher.read_text(encoding="utf-8")
        assert 'SOURCE_INFO_PATH:?' not in text, launcher
        assert 'config["data"]["source_info_path"]' not in text, launcher
        assert 'cfg["data"]["source_info_path"]' not in text, launcher

    config_paths = [
        Path("configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml"),
        *Path("configs/baselines").glob("*.yaml"),
        *Path("configs/ablation").glob("*.yaml"),
    ]
    for config_path in config_paths:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert "source_info_path" not in config["data"], config_path


def test_launcher_runs_each_variant_sequentially_on_six_gpus():
    launcher = Path("scripts/launch_final_ablation_6gpu_queue.sh").read_text(
        encoding="utf-8"
    )

    assert 'GPUS="${GPUS:-1,2,3,4,5,6}"' in launcher
    assert 'NPROC="${NPROC:-6}"' in launcher
    assert "VARIANTS=(" in launcher
    assert "final_vanilla_resshift" in launcher
    assert "final_spatial" not in launcher
    assert "final_t_only" not in launcher
    assert "final_xy_only" not in launcher
    assert "tmux new-window" not in launcher
    assert 'for variant in "${VARIANTS[@]}"' in launcher


def test_gpu_waiter_checks_every_gpu_in_a_comma_separated_set():
    waiter = Path("scripts/run_ablation_when_gpu_free.sh").read_text(
        encoding="utf-8"
    )

    assert "IFS=',' read -r -a gpu_ids" in waiter
    assert 'for gpu_id in "${gpu_ids[@]}"' in waiter


def test_gpu_waiter_coordinates_parallel_variant_claims():
    waiter = Path("scripts/run_ablation_when_gpu_free.sh").read_text(
        encoding="utf-8"
    )

    assert 'CLAIM_ROOT="${OUTPUT_ROOT}/.variant_claims"' in waiter
    assert 'DONE_ROOT="${OUTPUT_ROOT}/.variant_done"' in waiter
    assert 'if mkdir "${claim_dir}"' in waiter
    assert 'touch "${done_file}"' in waiter
    assert 'ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"' in waiter
