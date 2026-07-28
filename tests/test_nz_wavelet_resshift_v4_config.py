from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/nz_wavefield_wavelet_resshift_xyz_4x_v4.yaml"
LAUNCHER_PATH = ROOT / "run_nz_wavelet_resshift_xyz_4gpu_v4.sh"


def test_v4_config_locks_data_protocol_model_and_losses():
    config = yaml.safe_load(CONFIG_PATH.read_text())

    assert config["data"]["dataset_root"].endswith(
        "eventsplit_aligned_offset2_f5to79_seed42"
    )
    assert config["data"]["max_frame"] == 80
    assert config["data"]["temporal_window"] == 1
    assert config["data"]["patch_size"] == 64
    assert config["model"]["name"] == "WaveletResshiftV4"
    assert config["resshift"]["model"]["target"] == (
        "models.resshift.models.wavefront_v4.UNetModelSwinWaveletV4"
    )
    model_params = config["resshift"]["model"]["params"]
    assert model_params["lq_channels"] == 18
    assert model_params["wavelet_aux_channels"] == 6
    assert model_params["enable_joint_mixers"] is True
    assert model_params["enable_wavefront_attention"] is True
    assert model_params["enable_direction_bias"] is True
    assert config["wavelet"]["band_weights"] == [1.0, 1.0, 1.0, 1.0]
    assert config["wavelet"]["relative_l2_weight"] == 0.05
    assert config["optimize"]["loss"] == {"l1": 1.0}
    assert Path(config["wavefront_v4"]["pretrained_v3_path"]).is_file()


def test_full_training_is_blocked_until_validation_schedule_selection():
    config = yaml.safe_load(CONFIG_PATH.read_text())
    launcher = LAUNCHER_PATH.read_text()

    assert config["pcwg_schedule"]["status"] == "provisional"
    assert config["train"]["epochs"] == 160
    assert config["evaluation"]["expected_test_samples"] == 1725
    assert 'PHYS_GPUS="${PHYS_GPUS:-0,1,2,3}"' in launcher
    assert "schedule_selection.json" in launcher
    assert "provisional" in launcher
    assert "v4" in launcher.lower()


def test_launcher_copies_the_exact_v3_wavelet_statistics():
    launcher = LAUNCHER_PATH.read_text()

    assert "V3_WAVELET_STATS=" in launcher
    assert 'cp "${V3_WAVELET_STATS}" "${OUTPUT_DIR}/wavelet_stats.json"' in launcher
    assert '${DATASET}/wavelet_stats_train.json' not in launcher
