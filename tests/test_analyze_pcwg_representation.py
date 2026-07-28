import itertools

import numpy as np

from tools.analyze_pcwg_representation import (
    covariance_condition_number,
    off_diagonal_covariance_energy,
    transform_shift_sensitivity,
)


def _independent_binary_samples():
    return np.asarray(list(itertools.product((-1.0, 1.0), repeat=4)))


def test_identity_transform_has_zero_shift_sensitivity():
    field = np.arange(64, dtype=np.float64).reshape(8, 8)

    error = transform_shift_sensitivity(field, lambda value: value, dy=1, dx=-2)

    assert error == 0.0


def test_standardization_reduces_ill_scaled_covariance_condition_number():
    samples = _independent_binary_samples() * np.asarray([1e-3, 1.0, 1e2, 1e4])
    standardized = (samples - samples.mean(0)) / samples.std(0)

    assert covariance_condition_number(standardized) < covariance_condition_number(samples)


def test_cross_band_mixing_creates_off_diagonal_covariance_energy():
    independent = _independent_binary_samples()
    mixed = independent.copy()
    mixed[:, 1] = independent[:, 1] + 0.75 * independent[:, 0]

    assert off_diagonal_covariance_energy(independent) < 1e-12
    assert off_diagonal_covariance_energy(mixed) > 0.1
