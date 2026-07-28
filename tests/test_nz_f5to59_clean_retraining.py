from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.validate_nz_frame_cutoff_dataset import (
    scan_dataset_filenames,
    validate_manifest,
)
from tools.prepare_nz_frame_cutoff_configs import (
    prepare_v3_config,
    prepare_v4_config,
)


SPLIT_EVENTS = {
    "train": ["S1.TRAIN_A", "S1.TRAIN_B"],
    "valid": ["S1.VALID_A"],
    "test": ["S1.TEST_A"],
}


def make_manifest(*, min_frame, max_frame_exclusive, offset=2):
    frames_per_event = max_frame_exclusive - min_frame
    return {
        "frame_min_inclusive": min_frame,
        "frame_max_exclusive": max_frame_exclusive,
        "time_pairing": {"offset": offset},
        "components": ["X", "Y", "Z"],
        "splits": {
            split: {
                "event_count": len(events),
                "sample_count": len(events) * frames_per_event,
                "frame_min": min_frame,
                "frame_max": max_frame_exclusive - 1,
                "events": list(events),
            }
            for split, events in SPLIT_EVENTS.items()
        },
    }


def write_component_files(dataset_root, *, frames=range(5, 60)):
    for split, events in SPLIT_EVENTS.items():
        for resolution in ("hr", "lr"):
            for component in ("Vx", "Vy", "Vz"):
                directory = dataset_root / split / resolution / component
                directory.mkdir(parents=True)
                for event in events:
                    for frame in frames:
                        (directory / f"{event}_{frame:06d}.npy").touch()


def test_validate_manifest_accepts_exact_f5to59_protocol():
    reference = make_manifest(min_frame=5, max_frame_exclusive=80)
    candidate = make_manifest(min_frame=5, max_frame_exclusive=60)

    summary = validate_manifest(
        candidate,
        reference,
        min_frame=5,
        max_frame_exclusive=60,
    )

    assert summary == {"train": 110, "valid": 55, "test": 55}


def test_validate_manifest_rejects_changed_event_membership():
    reference = make_manifest(min_frame=5, max_frame_exclusive=80)
    candidate = make_manifest(min_frame=5, max_frame_exclusive=60)
    candidate["splits"]["test"]["events"][0] = "S1.LEAK"

    with pytest.raises(ValueError, match="test event membership"):
        validate_manifest(candidate, reference, 5, 60)


def test_validate_manifest_rejects_wrong_offset():
    reference = make_manifest(min_frame=5, max_frame_exclusive=80)
    candidate = make_manifest(min_frame=5, max_frame_exclusive=60, offset=1)

    with pytest.raises(ValueError, match="offset must be 2"):
        validate_manifest(candidate, reference, 5, 60)


def test_validate_manifest_rejects_wrong_sample_count():
    reference = make_manifest(min_frame=5, max_frame_exclusive=80)
    candidate = make_manifest(min_frame=5, max_frame_exclusive=60)
    candidate["splits"]["train"]["sample_count"] -= 1

    with pytest.raises(ValueError, match="train sample count"):
        validate_manifest(candidate, reference, 5, 60)


def test_scan_dataset_filenames_rejects_frame_60(tmp_path):
    write_component_files(tmp_path, frames=(5, 59, 60))

    with pytest.raises(ValueError, match=r"outside.*\[5, 60\)"):
        scan_dataset_filenames(tmp_path, 5, 60)


def test_scan_dataset_filenames_accepts_exact_component_counts(tmp_path):
    write_component_files(tmp_path, frames=(5, 59))

    counts = scan_dataset_filenames(tmp_path, 5, 60)

    assert counts["train"]["hr"]["Vx"] == 4
    assert counts["valid"]["lr"]["Vy"] == 2
    assert counts["test"]["hr"]["Vz"] == 2


def base_config():
    return {
        "data": {"dataset_root": "/old/f5to79", "max_frame": 80},
        "evaluation": {"expected_test_samples": 1725},
        "log": {"log_dir": "/old/run"},
        "schedule": {"step_size": 80},
        "train": {
            "epochs": 160,
            "load_ckpt": True,
            "ckpt_path": "/old/model.pth",
            "saving_name": "old",
            "saving_path": "/old/run",
        },
        "wavefront_v4": {
            "pretrained_v3_path": "/old/f5to79/best_model.pth",
            "loss_delay_epochs": 5,
            "loss_warmup_epochs": 15,
        },
        "wavelet": {
            "stats_ready": True,
            "mean": [2.0] * 12,
            "std": [3.0] * 12,
        },
    }


def test_prepare_v3_config_uses_clean_budget_and_random_initialization(tmp_path):
    config = prepare_v3_config(
        base_config(),
        tmp_path / "dataset_f5to59",
        tmp_path / "v3",
    )

    assert config["data"]["max_frame"] == 60
    assert config["data"]["dataset_root"] == str(
        (tmp_path / "dataset_f5to59").resolve()
    )
    assert config["train"]["epochs"] == 410
    assert config["schedule"]["step_size"] == 205
    assert config["train"]["load_ckpt"] is False
    assert config["train"]["ckpt_path"] == ""
    assert config["wavelet"]["stats_ready"] is False
    assert config["wavelet"]["mean"] == []
    assert config["wavelet"]["std"] == []
    assert "f5to59_clean" in config["train"]["saving_name"]


def test_prepare_v4_config_uses_only_clean_v3_and_budget(tmp_path):
    checkpoint = tmp_path / "clean_v3" / "best_model.pth"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    stats = {"mean": [0.0] * 12, "std": [1.0] * 12}

    config = prepare_v4_config(
        base_config(),
        tmp_path / "dataset_f5to59",
        checkpoint,
        stats,
        tmp_path / "v4",
    )

    assert config["data"]["max_frame"] == 60
    assert config["wavefront_v4"]["pretrained_v3_path"] == str(
        checkpoint.resolve()
    )
    assert "f5to79" not in config["wavefront_v4"]["pretrained_v3_path"]
    assert config["train"]["epochs"] == 220
    assert config["schedule"]["step_size"] == 110
    assert config["wavefront_v4"]["loss_delay_epochs"] == 7
    assert config["wavefront_v4"]["loss_warmup_epochs"] == 21
    assert config["evaluation"]["expected_test_samples"] == 1265
    assert config["wavelet"]["mean"] == stats["mean"]
    assert config["wavelet"]["std"] == stats["std"]


def test_prepare_v4_config_rejects_checkpoint_that_saw_late_frames(tmp_path):
    checkpoint = tmp_path / "f5to79" / "best_model.pth"
    checkpoint.parent.mkdir()
    checkpoint.touch()

    with pytest.raises(ValueError, match="frames 60-79"):
        prepare_v4_config(
            base_config(),
            tmp_path / "dataset_f5to59",
            checkpoint,
            {"mean": [0.0] * 12, "std": [1.0] * 12},
            tmp_path / "v4",
        )


def test_prepare_v4_config_rejects_invalid_wavelet_statistics(tmp_path):
    checkpoint = tmp_path / "clean_v3" / "best_model.pth"
    checkpoint.parent.mkdir()
    checkpoint.touch()

    with pytest.raises(ValueError, match="12 wavelet channels"):
        prepare_v4_config(
            base_config(),
            tmp_path / "dataset_f5to59",
            checkpoint,
            {"mean": [0.0] * 11, "std": [1.0] * 12},
            tmp_path / "v4",
        )
