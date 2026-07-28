import torch

from models.resshift.models.unet import UNetModelSwinWavelet
from models.resshift.models.wavefront_v4 import UNetModelSwinWaveletV4
from trainers import _trainer_dict
from trainers.wavelet_resshift_v4 import WaveletResshiftV4Trainer
from utils.loss import LossRecord


def _small_wavelet_unet_kwargs():
    return {
        "image_size": 16,
        "in_channels": 12,
        "model_channels": 32,
        "out_channels": 12,
        "num_res_blocks": [1, 1],
        "attention_resolutions": [],
        "channel_mult": [1, 2],
        "num_head_channels": 16,
        "swin_depth": 1,
        "swin_embed_dim": 32,
        "window_size": 4,
        "cond_lq": True,
        "lq_size": 16,
        "lq_channels": 18,
        "wavelet_channels_per_band": 3,
        "wavelet_aux_channels": 6,
    }


def _register_wavelet_buffers(model):
    model.register_buffer("wavelet_mean", torch.zeros(12))
    model.register_buffer("wavelet_std", torch.ones(12))
    model.register_buffer("wavelet_band_weights", torch.ones(4))


def test_v4_trainer_is_registered_without_replacing_v3():
    assert _trainer_dict["WaveletResshiftV4"] is WaveletResshiftV4Trainer
    assert _trainer_dict["WaveletResshift"].__name__ == "WaveletResshiftTrainer"


def test_v4_settings_have_safe_weights_and_equal_default_bands():
    settings = WaveletResshiftV4Trainer.resolve_v4_settings(
        {
            "wavefront_v4": {
                "phase_weight": 0.002,
                "coherence_weight": 0.003,
                "polarization_weight": 0.001,
            },
            "wavelet": {},
        }
    )

    assert settings["phase_weight"] >= 0
    assert settings["coherence_weight"] >= 0
    assert settings["polarization_weight"] >= 0
    assert settings["band_weights"] == [1.0, 1.0, 1.0, 1.0]


def test_disabled_or_delayed_wavefront_losses_are_not_computed():
    assert not WaveletResshiftV4Trainer.wavefront_loss_is_enabled(0.0, 1.0)
    assert not WaveletResshiftV4Trainer.wavefront_loss_is_enabled(0.002, 0.0)
    assert WaveletResshiftV4Trainer.wavefront_loss_is_enabled(0.002, 0.5)


def test_v4_loss_logging_preserves_batch_mean_values():
    record = LossRecord(["loss", "warmup"])

    WaveletResshiftV4Trainer.update_loss_record(
        record,
        {"loss": 0.64, "warmup": 1.0 / 15.0},
        batch_size=64,
    )

    assert record.to_dict()["loss"] == 0.64
    assert record.to_dict()["warmup"] == 1.0 / 15.0


def test_v3_model_only_initialization_does_not_resume_training_state(tmp_path):
    v3 = UNetModelSwinWavelet(**_small_wavelet_unet_kwargs())
    _register_wavelet_buffers(v3)
    checkpoint = tmp_path / "v3_checkpoint.pth"
    torch.save(
        {
            "epoch": 300,
            "model_state_dict": v3.state_dict(),
            "optimizer_state_dict": {"must_not": "load"},
        },
        checkpoint,
    )

    trainer = WaveletResshiftV4Trainer.__new__(WaveletResshiftV4Trainer)
    trainer.model = UNetModelSwinWaveletV4(
        **_small_wavelet_unet_kwargs(),
        wavefront_num_heads=4,
        wavefront_window_size=4,
    )
    _register_wavelet_buffers(trainer.model)
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-3)
    trainer.start_epoch = 0
    trainer.dist = False
    trainer.main_log = lambda _message: None

    report = trainer.load_v3_model_only(checkpoint)

    assert report["added_v4_keys"]
    assert trainer.start_epoch == 0
    assert trainer.optimizer.param_groups[0]["lr"] == 1e-3
