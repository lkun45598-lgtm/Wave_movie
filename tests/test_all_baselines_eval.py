import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_all_baselines import DEFAULT_MODEL_RUNS  # noqa: E402


EXPECTED_MODELS = {
    "EDM",
    "FNO",
    "UNet2d",
    "EDSR",
    "MWCNN",
    "SwinIR",
    "HAT",
    "DRCT",
}


def test_default_evaluation_covers_all_trained_baselines():
    assert set(DEFAULT_MODEL_RUNS) == EXPECTED_MODELS
    assert len(DEFAULT_MODEL_RUNS) == len(EXPECTED_MODELS)
