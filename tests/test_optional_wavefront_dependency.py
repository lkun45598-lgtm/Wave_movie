import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_ROOT))


def test_non_dtcwt_wavefront_losses_import_without_optional_dependency():
    from trainers.wavefront_losses import WavefrontCoherenceLoss  # noqa: E402

    loss = WavefrontCoherenceLoss()
    prediction = torch.randn(1, 3, 8, 8)
    target = torch.randn(1, 3, 8, 8)

    value = loss(prediction, target)

    assert torch.isfinite(value)
