import copy
import os
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_ROOT))

from utils.helper import (  # noqa: E402
    prepare_entrypoint_config,
    resolve_predict_checkpoint_path,
)


class EntrypointConfigTests(unittest.TestCase):
    def test_cli_mode_wins_config_mode(self):
        args = {
            "mode": "train",
            "data": {"predict_only": True},
            "train": {"distribute": False},
        }

        resolved = prepare_entrypoint_config(args, "test", single_process=True)

        self.assertEqual(resolved["mode"], "test")
        self.assertNotIn("predict_only", resolved["data"])

    def test_predict_mode_marks_predict_only_and_keeps_mode(self):
        args = {
            "mode": "train",
            "data": {},
            "train": {"distribute": False},
        }

        resolved = prepare_entrypoint_config(args, "predict", single_process=True)

        self.assertEqual(resolved["mode"], "predict")
        self.assertTrue(resolved["data"]["predict_only"])

    def test_single_process_disables_uninitialized_ddp(self):
        args = {
            "mode": "train",
            "data": {},
            "train": {"distribute": True, "distribute_mode": "DDP"},
        }

        resolved = prepare_entrypoint_config(args, "train", single_process=True)

        self.assertFalse(resolved["train"]["distribute"])

    def test_distributed_entrypoint_preserves_ddp(self):
        args = {
            "mode": "train",
            "data": {},
            "train": {"distribute": True, "distribute_mode": "DDP"},
        }

        resolved = prepare_entrypoint_config(args, "train", single_process=False)

        self.assertTrue(resolved["train"]["distribute"])

    def test_predict_checkpoint_override_precedes_default(self):
        args = {"train": {"predict_ckpt_path": "/tmp/custom.pth"}}
        self.assertEqual(
            resolve_predict_checkpoint_path(args, "/tmp/run"),
            "/tmp/custom.pth",
        )

    def test_predict_checkpoint_defaults_to_best_model(self):
        args = {"train": {}}
        self.assertEqual(
            resolve_predict_checkpoint_path(args, "/tmp/run"),
            os.path.join("/tmp/run", "best_model.pth"),
        )


if __name__ == "__main__":
    unittest.main()
