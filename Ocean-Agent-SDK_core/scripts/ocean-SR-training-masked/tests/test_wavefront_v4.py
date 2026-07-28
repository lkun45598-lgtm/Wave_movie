import pytest
import torch

from models.resshift.models.unet import UNetModelSwinWavelet
from models.resshift.models.wavefront_v4 import (
    JointWaveletBandMixer,
    UNetModelSwinWaveletV4,
    WavefrontGeometryEncoder,
    WavefrontGuidedOverlapAttention,
)


def test_joint_wavelet_band_mixer_is_identity_at_initialization():
    module = JointWaveletBandMixer(channels=12, hidden_channels=48)
    inputs = torch.randn(2, 12, 16, 16)

    torch.testing.assert_close(module(inputs), inputs)


def test_geometry_encoder_returns_finite_normal_and_coherence():
    ramp = torch.linspace(-1.0, 1.0, 32).view(1, 1, 1, 32)
    fields = ramp.expand(2, 3, 32, 32)

    geometry = WavefrontGeometryEncoder(eps=1e-6)(
        fields,
        output_size=(16, 16),
    )

    assert geometry.shape == (2, 3, 16, 16)
    assert torch.isfinite(geometry).all()
    assert torch.all((geometry[:, 2] >= 0) & (geometry[:, 2] <= 1))
    normal_norm = torch.linalg.vector_norm(geometry[:, :2], dim=1)
    active = geometry[:, 2] > 0
    torch.testing.assert_close(
        normal_norm[active],
        torch.ones_like(normal_norm[active]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_geometry_encoder_quiet_field_has_zero_geometry():
    geometry = WavefrontGeometryEncoder()(torch.zeros(2, 3, 32, 32))

    torch.testing.assert_close(geometry, torch.zeros_like(geometry))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for AMP")
def test_geometry_encoder_keeps_eigendecomposition_fp32_under_cuda_amp():
    fields = torch.randn(2, 3, 32, 32, device="cuda")
    encoder = WavefrontGeometryEncoder().cuda()

    with torch.amp.autocast("cuda", enabled=True):
        geometry = encoder(fields)

    assert geometry.dtype == torch.float32
    assert torch.isfinite(geometry).all()


def test_guided_overlap_attention_is_identity_at_initialization():
    block = WavefrontGuidedOverlapAttention(
        channels=96,
        num_heads=3,
        window_size=8,
        overlap_ratio=0.5,
    )
    features = torch.randn(2, 96, 16, 16)
    geometry = torch.zeros(2, 3, 16, 16)

    output = block(features, geometry)

    assert output.shape == features.shape
    torch.testing.assert_close(output, features)


def test_guided_overlap_attention_pads_and_crops_nondivisible_input():
    block = WavefrontGuidedOverlapAttention(
        channels=12,
        num_heads=3,
        window_size=4,
        overlap_ratio=0.5,
        shift_size=2,
    )
    features = torch.randn(1, 12, 15, 17)
    geometry = torch.randn(1, 3, 15, 17)
    geometry[:, 2].sigmoid_()

    output = block(features, geometry)

    assert output.shape == features.shape
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, features)


def test_direction_bias_prefers_tangential_offset():
    block = WavefrontGuidedOverlapAttention(
        channels=12,
        num_heads=3,
        window_size=4,
        overlap_ratio=0.5,
    )
    normal = torch.tensor([1.0, 0.0])

    tangential = block.direction_penalty(normal, torch.tensor([0.0, 1.0]))
    normal_direction = block.direction_penalty(normal, torch.tensor([1.0, 0.0]))

    assert tangential < normal_direction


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


def _register_wavelet_test_buffers(model):
    model.register_buffer("wavelet_mean", torch.linspace(-0.1, 0.1, 12))
    model.register_buffer("wavelet_std", torch.linspace(0.5, 1.5, 12))
    model.register_buffer("wavelet_band_weights", torch.ones(4))


def test_v4_loads_v3_state_strictly_and_starts_equivalent():
    torch.manual_seed(7)
    v3 = UNetModelSwinWavelet(**_small_wavelet_unet_kwargs())
    _register_wavelet_test_buffers(v3)
    v4 = UNetModelSwinWaveletV4(
        **_small_wavelet_unet_kwargs(),
        wavefront_num_heads=4,
        wavefront_window_size=4,
    )
    _register_wavelet_test_buffers(v4)

    report = v4.load_v3_state_dict(v3.state_dict())

    assert v4.lq_channels == 18
    assert report["added_v4_keys"]
    assert all(
        key.startswith(v4.v4_state_prefixes) for key in report["added_v4_keys"]
    )

    noisy = torch.randn(1, 12, 16, 16)
    low_quality = torch.randn(1, 18, 16, 16)
    timesteps = torch.tensor([5])
    v3.eval()
    v4.eval()
    with torch.no_grad():
        expected = v3(noisy, timesteps, lq=low_quality)
        actual = v4(noisy, timesteps, lq=low_quality)

    assert actual.shape == noisy.shape
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_v4_architecture_switches_recover_frozen_v3_path():
    model = UNetModelSwinWaveletV4(
        **_small_wavelet_unet_kwargs(),
        wavefront_num_heads=4,
        wavefront_window_size=4,
        enable_joint_mixers=False,
        enable_wavefront_attention=False,
        enable_direction_bias=False,
    )

    new_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith(model.v4_state_prefixes)
    ]
    assert new_parameters
    assert not any(parameter.requires_grad for parameter in new_parameters)
