import numpy as np

from tools.wavefront_structure_metrics import (
    StructureMetricAggregator,
    compute_wavefront_structure_metrics,
    fragmentation_score,
    symmetric_chamfer_distance,
)


def _ridge_field(size=48):
    yy, xx = np.mgrid[:size, :size]
    ridge = np.exp(-0.5 * ((xx - size / 2) / 1.5) ** 2)
    envelope = np.exp(-0.5 * ((yy - size / 2) / 14.0) ** 2)
    scalar = ridge * envelope
    return np.stack((scalar, 0.7 * scalar, -0.3 * scalar), axis=0).astype(np.float32)


def test_identical_field_has_zero_structure_errors():
    target = _ridge_field()

    metrics = compute_wavefront_structure_metrics(target, target)

    assert metrics["dtcwt_phase_error"] == 0.0
    assert metrics["orientation_error_degrees"] == 0.0
    assert metrics["ridge_chamfer_distance"] == 0.0


def test_translation_increases_symmetric_ridge_chamfer_distance():
    target_ridge = np.zeros((32, 32), dtype=bool)
    target_ridge[5:27, 16] = True
    shifted_ridge = np.zeros_like(target_ridge)
    shifted_ridge[5:27, 18] = True

    assert symmetric_chamfer_distance(target_ridge, target_ridge) == 0.0
    assert symmetric_chamfer_distance(shifted_ridge, target_ridge) > 0.0


def test_splitting_a_ridge_increases_fragmentation():
    connected = np.zeros((32, 32), dtype=bool)
    connected[4:28, 16] = True
    split = connected.copy()
    split[14:18, 16] = False

    assert fragmentation_score(split) > fragmentation_score(connected)


def test_quiet_fields_are_invalid_instead_of_artificial_zeros():
    quiet = np.zeros((3, 32, 32), dtype=np.float32)
    metrics = compute_wavefront_structure_metrics(quiet, quiet)
    aggregator = StructureMetricAggregator()

    aggregator.update(metrics)
    summary = aggregator.summary()

    assert all(value is None for value in metrics.values())
    assert summary["valid_samples"] == 0
    assert summary["invalid_samples"] == 1
