import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_ROOT))

from models.resshift.models.wavefront_v5 import TemporalWaveletGate  # noqa: E402


def test_temporal_wavelet_gate_preserves_band_major_shape_and_is_identity_at_init():
    torch.manual_seed(7)
    module = TemporalWaveletGate(
        temporal_window=5,
        channels_per_frame=3,
        hidden_channels=8,
    )
    inputs = torch.randn(2, 4 * 5 * 3, 8, 10)

    outputs = module(inputs)

    assert outputs.shape == inputs.shape
    assert torch.allclose(outputs, inputs, atol=1e-6, rtol=1e-6)


def test_temporal_wavelet_gate_uses_band_major_frame_order():
    module = TemporalWaveletGate(temporal_window=5, channels_per_frame=3)
    inputs = torch.arange(60, dtype=torch.float32).reshape(1, 60, 1, 1)

    frame_major = module._band_major_to_frame_major(inputs)

    expected = torch.tensor(
        [
            [[0, 1, 2, 15, 16, 17, 30, 31, 32, 45, 46, 47]],
            [[3, 4, 5, 18, 19, 20, 33, 34, 35, 48, 49, 50]],
            [[6, 7, 8, 21, 22, 23, 36, 37, 38, 51, 52, 53]],
            [[9, 10, 11, 24, 25, 26, 39, 40, 41, 54, 55, 56]],
            [[12, 13, 14, 27, 28, 29, 42, 43, 44, 57, 58, 59]],
        ],
        dtype=torch.float32,
    ).reshape(1, 5, 12, 1, 1)

    assert torch.equal(frame_major, expected)


def test_temporal_wavelet_gate_rejects_incompatible_channel_count():
    module = TemporalWaveletGate(temporal_window=5, channels_per_frame=3)

    with pytest.raises(ValueError, match="band-major"):
        module(torch.randn(1, 59, 8, 8))


def test_temporal_wavelet_gate_backpropagates_after_residual_scale_is_enabled():
    module = TemporalWaveletGate(
        temporal_window=5,
        channels_per_frame=3,
        hidden_channels=8,
    )
    module.residual_scale.data.fill_(1.0)
    inputs = torch.randn(2, 60, 8, 8, requires_grad=True)

    module(inputs).square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert any(parameter.grad is not None for parameter in module.parameters())
