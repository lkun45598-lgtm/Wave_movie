"""Model-independent metrics for decoded physical wavefields."""

import numpy as np
from skimage.metrics import structural_similarity


DEFAULT_CSI_THRESHOLDS = (0.05, 0.10, 0.20)
_EPSILON = np.finfo(np.float64).eps


def _csi_key(threshold_fraction):
    scaled = int(round(float(threshold_fraction) * 100.0))
    return f"csi_{scaled:03d}"


def validate_csi_thresholds(thresholds):
    """Return validated CSI threshold fractions in ascending order."""
    values = tuple(float(value) for value in thresholds)
    if not values:
        raise ValueError("at least one CSI threshold is required")
    if any(
        not np.isfinite(value) or not 0.0 < value < 1.0
        for value in values
    ):
        raise ValueError(
            "CSI thresholds must be finite fractions between zero and one"
        )
    if any(
        abs(value * 100.0 - round(value * 100.0)) > 1e-9
        for value in values
    ):
        raise ValueError(
            "CSI thresholds must use whole percentage points"
        )
    ordered = tuple(sorted(values))
    if len(set(ordered)) != len(ordered):
        raise ValueError("CSI thresholds must be unique")
    return ordered


def validate_wavefields(prediction, target):
    """Return validated float64 wavefields in H x W x C layout."""
    prediction_array = np.asarray(prediction, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if prediction_array.shape != target_array.shape:
        raise ValueError("prediction and target must have identical shapes")
    if prediction_array.ndim != 3:
        raise ValueError("wavefields must use H x W x C layout")
    if min(prediction_array.shape[:2]) < 3 or prediction_array.shape[2] < 1:
        raise ValueError(
            "wavefields require at least a 3 x 3 grid and one component"
        )
    if not np.isfinite(prediction_array).all() or not np.isfinite(
        target_array
    ).all():
        raise ValueError("prediction and target must contain only finite values")
    return prediction_array, target_array


def _validate_component_fields(prediction, target):
    prediction_array = np.asarray(prediction, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if prediction_array.shape != target_array.shape or prediction_array.ndim != 2:
        raise ValueError("component fields must have identical H x W shapes")
    if not np.isfinite(prediction_array).all() or not np.isfinite(
        target_array
    ).all():
        raise ValueError("component fields must contain only finite values")
    return prediction_array, target_array


def correlation(prediction, target):
    """Return the spatial Pearson correlation coefficient."""
    prediction_array, target_array = _validate_component_fields(
        prediction,
        target,
    )
    prediction_flat = prediction_array.reshape(-1)
    target_flat = target_array.reshape(-1)
    if prediction_flat.std() < 1e-12 or target_flat.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(prediction_flat, target_flat)[0, 1])


def spectral_relative_errors(prediction, target):
    """Return relative power-spectrum errors in three radial bands."""
    prediction_array, target_array = _validate_component_fields(
        prediction,
        target,
    )
    height, width = target_array.shape
    frequency_y = np.fft.fftfreq(height)[:, None]
    frequency_x = np.fft.rfftfreq(width)[None, :]
    radius = np.sqrt(
        frequency_y * frequency_y + frequency_x * frequency_x
    )
    prediction_power = (
        np.abs(np.fft.rfft2(prediction_array, norm="ortho")) ** 2
    )
    target_power = np.abs(np.fft.rfft2(target_array, norm="ortho")) ** 2
    bands = {
        "spectral_low": radius < 0.15,
        "spectral_mid": (radius >= 0.15) & (radius < 0.30),
        "spectral_high": radius >= 0.30,
    }
    errors = {}
    for name, mask in bands.items():
        denominator = float(target_power[mask].sum())
        numerator = float(
            np.abs(prediction_power[mask] - target_power[mask]).sum()
        )
        errors[name] = numerator / max(denominator, 1e-20)
    return errors


def critical_success_index(prediction, target, threshold_fraction):
    """Return CSI for an HR-relative absolute-amplitude event threshold."""
    prediction_array, target_array = _validate_component_fields(
        prediction,
        target,
    )
    threshold = validate_csi_thresholds((threshold_fraction,))[0]
    target_peak = float(np.max(np.abs(target_array)))
    if target_peak <= _EPSILON:
        prediction_peak = float(np.max(np.abs(prediction_array)))
        return 1.0 if prediction_peak <= _EPSILON else 0.0

    physical_threshold = threshold * target_peak
    prediction_event = np.abs(prediction_array) >= physical_threshold
    target_event = np.abs(target_array) >= physical_threshold
    true_positive = int(np.count_nonzero(prediction_event & target_event))
    false_positive = int(np.count_nonzero(prediction_event & ~target_event))
    false_negative = int(np.count_nonzero(~prediction_event & target_event))
    return float(
        true_positive / (true_positive + false_positive + false_negative)
    )


def compute_component_metrics(
    prediction,
    target,
    csi_thresholds=DEFAULT_CSI_THRESHOLDS,
):
    """Compute the complete metric set for one physical field component."""
    prediction_array, target_array = _validate_component_fields(
        prediction,
        target,
    )
    if min(target_array.shape) < 3:
        raise ValueError("SSIM requires component fields of at least 3 x 3")
    thresholds = validate_csi_thresholds(csi_thresholds)
    difference = prediction_array - target_array
    mse = float(np.mean(difference**2))
    mae = float(np.mean(np.abs(difference)))
    rmse = float(np.sqrt(mse))
    data_range = float(target_array.max() - target_array.min())
    if data_range <= _EPSILON:
        psnr = 0.0
    elif mse == 0.0:
        psnr = float(
            20.0 * np.log10(data_range / np.sqrt(_EPSILON))
        )
    else:
        psnr = float(20.0 * np.log10(data_range / rmse))

    window_size = min(7, min(target_array.shape))
    if window_size % 2 == 0:
        window_size -= 1
    ssim = float(
        structural_similarity(
            target_array,
            prediction_array,
            data_range=max(data_range, _EPSILON),
            win_size=window_size,
        )
    )
    target_std = float(target_array.std())
    record = {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "psnr": psnr,
        "ssim": ssim,
        "corr": correlation(prediction_array, target_array),
        "std_ratio": (
            float(prediction_array.std() / target_std)
            if target_std >= 1e-12
            else 0.0
        ),
    }
    record.update(spectral_relative_errors(prediction_array, target_array))
    for threshold in thresholds:
        record[_csi_key(threshold)] = critical_success_index(
            prediction_array,
            target_array,
            threshold,
        )
    return record


def compute_sample_metrics(
    prediction,
    target,
    csi_thresholds=DEFAULT_CSI_THRESHOLDS,
):
    """Compute one metric dictionary per H x W x C field component."""
    prediction_array, target_array = validate_wavefields(prediction, target)
    thresholds = validate_csi_thresholds(csi_thresholds)
    return [
        compute_component_metrics(
            prediction_array[..., channel],
            target_array[..., channel],
            thresholds,
        )
        for channel in range(target_array.shape[-1])
    ]


def metric_configuration(csi_thresholds=DEFAULT_CSI_THRESHOLDS):
    """Return machine-readable metadata describing all metric conventions."""
    thresholds = validate_csi_thresholds(csi_thresholds)
    return {
        "input_space": "decoded physical wavefield",
        "psnr_data_range": "per-sample, per-component HR max minus min",
        "ssim_implementation": "skimage.metrics.structural_similarity",
        "spectral_bands": {
            "low": "normalized radial frequency < 0.15",
            "mid": "0.15 <= normalized radial frequency < 0.30",
            "high": "normalized radial frequency >= 0.30",
        },
        "csi": {
            "event_definition": "abs(field) >= threshold",
            "threshold_reference": (
                "per-sample, per-component max(abs(HR))"
            ),
            "threshold_fractions": list(thresholds),
            "metric_fields": [_csi_key(value) for value in thresholds],
        },
    }


__all__ = [
    "DEFAULT_CSI_THRESHOLDS",
    "compute_component_metrics",
    "compute_sample_metrics",
    "correlation",
    "critical_success_index",
    "metric_configuration",
    "spectral_relative_errors",
    "validate_csi_thresholds",
    "validate_wavefields",
]
