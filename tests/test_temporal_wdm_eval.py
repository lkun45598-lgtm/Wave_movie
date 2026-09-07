import numpy as np

from scripts.evaluate_wdm_paper_metrics import (
    _summarize_target_accumulators,
    iter_sequence_pairs,
)


class _Dataset:
    def __init__(self):
        self.x = np.zeros((2, 1, 1, 1), dtype=np.float32)
        self.temporal_supervision_indices = np.asarray(
            [[0, 0, 1], [0, 1, 1]], dtype=np.int64
        )


class _Loader:
    def __init__(self):
        self.dataset = _Dataset()


class _Trainer:
    patch_mode = True
    temporal_output_window = 3

    def __init__(self):
        self.test_loader = _Loader()

    def _reconstruct_full_image(self, index, return_temporal_sequence=False):
        assert return_temporal_sequence is True
        prediction = np.full((3, 2, 2, 1), index, dtype=np.float32)
        target = np.full((3, 2, 2, 1), index + 10, dtype=np.float32)
        return {
            "sr_sequence": prediction,
            "hr_sequence": target,
            "target_indices": np.asarray([0, 0, 1], dtype=np.int64),
        }


def test_iter_sequence_pairs_preserves_all_temporal_output_slots():
    pairs = list(iter_sequence_pairs(_Trainer(), "patch"))

    assert len(pairs) == 2
    prediction, target, target_indices = pairs[0]
    assert prediction.shape == (3, 2, 2, 1)
    assert target.shape == (3, 2, 2, 1)
    assert target_indices.tolist() == [0, 0, 1]
    # The iterator must expose all five/three slots; it must not apply the
    # legacy center-frame selector before metric computation.
    assert np.unique(prediction[:, 0, 0, 0]).tolist() == [0.0]


def test_target_frame_summary_gives_each_duplicate_target_equal_weight():
    # The same physical target can be emitted by more than one overlapping
    # temporal window.  The unique-frame summary must average those predictions
    # per target first, rather than letting overlap multiplicity change weights.
    acc_a = {
        channel: {key: [float(channel + 1)] for key in (
            "mae", "mse", "rmse", "psnr", "ssim", "csi", "himse",
            "q0", "q1", "q2", "spec",
        )}
        for channel in range(3)
    }
    acc_b = {
        channel: {key: [float(10 + channel + 1)] for key in acc_a[channel]}
        for channel in range(3)
    }
    summary = _summarize_target_accumulators({0: acc_a, 1: acc_b})

    # Per-channel means are [(1+11)/2, (2+12)/2, (3+13)/2].
    assert summary["per_channel"]["Vx"]["rmse"] == 6.0
    assert summary["per_channel"]["Vy"]["rmse"] == 7.0
    assert summary["per_channel"]["Vz"]["rmse"] == 8.0
    assert summary["avg"]["rmse"] == 7.0
