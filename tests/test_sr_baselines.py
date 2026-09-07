import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_ROOT))

from models import _model_dict  # noqa: E402
from trainers import _trainer_dict  # noqa: E402


BASE_PARAMS = {
    "in_channels": 3,
    "out_channels": 3,
    "scale_factor": 4,
    "features": 8,
    "num_blocks": 2,
    "growth_channels": 8,
    "window_size": 4,
    "depth": 2,
}


@pytest.mark.parametrize("name", ["EDSR", "RCAN", "MWCNN", "D2UNet", "SwinIR", "HAT", "DRCT"])
def test_baseline_models_return_hr_nhwc_and_backpropagate(name):
    model = _model_dict[name](dict(BASE_PARAMS))
    model.train()
    x = torch.randn(1, 50, 37, 3, requires_grad=True)
    output = model(x)
    assert output.shape == (1, 200, 148, 3)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_baseline_model_rejects_non_nhwc_input():
    model = _model_dict["EDSR"](dict(BASE_PARAMS))
    with pytest.raises(ValueError, match="NHWC"):
        model(torch.randn(1, 3, 50, 37))


@pytest.mark.parametrize("name", ["EDSR", "RCAN", "MWCNN", "D2UNet", "SwinIR", "HAT", "DRCT"])
def test_baseline_models_have_base_trainer_registration(name):
    assert name in _trainer_dict
