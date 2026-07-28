"""Model-independent phase and wavefront-connectivity metrics."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage
from skimage.measure import label
from skimage.morphology import skeletonize


def _as_chw(field):
    field = np.asarray(field, dtype=np.float32)
    if field.ndim != 3:
        raise ValueError(f"field must be three-dimensional, got {field.shape}")
    if field.shape[0] == 3:
        result = field
    elif field.shape[-1] == 3:
        result = np.moveaxis(field, -1, 0)
    else:
        raise ValueError("field must contain exactly three Vx/Vy/Vz components")
    if not np.isfinite(result).all():
        raise ValueError("field contains NaN or infinity")
    return np.ascontiguousarray(result)


def _amplitude(field):
    return np.sqrt(np.square(field, dtype=np.float64).sum(axis=0)).astype(np.float32)


def dtcwt_phase_error(prediction, target, active_ratio=0.05, eps=1e-8):
    """Return target-amplitude-weighted mean absolute DTCWT phase error."""
    prediction = _as_chw(prediction)
    target = _as_chw(target)
    target_amplitude = _amplitude(target)
    if float(target_amplitude.max()) <= eps:
        return None
    if np.array_equal(prediction, target):
        return 0.0

    try:
        import torch
        from pytorch_wavelets import DTCWTForward
    except ImportError as error:
        raise ImportError(
            "DTCWT structure metrics require `pip install -r "
            "Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/requirements-pcwg.txt`"
        ) from error

    transform = DTCWTForward(
        J=1,
        biort="near_sym_a",
        qshift="qshift_a",
        mode="symmetric",
    )
    with torch.no_grad():
        prediction_tensor = torch.from_numpy(prediction).unsqueeze(0)
        target_tensor = torch.from_numpy(target).unsqueeze(0)
        _, prediction_high = transform(prediction_tensor)
        _, target_high = transform(target_tensor)
        prediction_complex = prediction_high[0]
        target_complex = target_high[0]
        amplitude = torch.linalg.vector_norm(target_complex, dim=-1)
        peak = amplitude.amax(dim=(-2, -1), keepdim=True)
        active = (peak > eps) & (amplitude >= active_ratio * peak)
        weight = torch.where(active, amplitude, 0.0)
        if not bool(active.any()):
            return None
        dot = (prediction_complex * target_complex).sum(dim=-1)
        prediction_norm = torch.linalg.vector_norm(prediction_complex, dim=-1)
        cosine = dot / (prediction_norm * amplitude).clamp_min(eps)
        angle = torch.acos(cosine.clamp(-1.0, 1.0))
        return float(((angle * weight).sum() / weight.sum().clamp_min(eps)).item())


def _structure_tensor(field, sigma=1.0, eps=1e-8):
    amplitude = ndimage.gaussian_filter(_amplitude(field), sigma=sigma, mode="nearest")
    grad_y, grad_x = np.gradient(amplitude)
    jxx = ndimage.gaussian_filter(grad_x * grad_x, sigma=sigma, mode="nearest")
    jxy = ndimage.gaussian_filter(grad_x * grad_y, sigma=sigma, mode="nearest")
    jyy = ndimage.gaussian_filter(grad_y * grad_y, sigma=sigma, mode="nearest")
    trace = jxx + jyy
    discriminant = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy**2, 0.0))
    coherence = discriminant / np.maximum(trace, eps)
    angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    normal = np.stack((np.cos(angle), np.sin(angle)), axis=0)
    return amplitude, normal, np.clip(coherence, 0.0, 1.0), trace


def structure_tensor_orientation_error(
    prediction,
    target,
    active_ratio=0.05,
    coherence_floor=0.05,
    eps=1e-8,
):
    """Return sign-invariant target-weighted normal error in degrees."""
    prediction = _as_chw(prediction)
    target = _as_chw(target)
    target_amplitude, target_normal, target_coherence, target_energy = _structure_tensor(
        target,
        eps=eps,
    )
    if float(target_amplitude.max()) <= eps or float(target_energy.max()) <= eps:
        return None
    active = (
        (target_amplitude >= active_ratio * target_amplitude.max())
        & (target_energy >= active_ratio * target_energy.max())
        & (target_coherence >= coherence_floor)
    )
    if not active.any():
        return None
    if np.array_equal(prediction, target):
        return 0.0
    _, prediction_normal, _, _ = _structure_tensor(prediction, eps=eps)
    absolute_dot = np.abs((prediction_normal * target_normal).sum(axis=0))
    angle = np.degrees(np.arccos(np.clip(absolute_dot, 0.0, 1.0)))
    weight = np.where(active, target_energy * target_coherence, 0.0)
    return float((angle * weight).sum() / max(float(weight.sum()), eps))


def extract_target_normal_ridge(
    field,
    target,
    active_ratio=0.05,
    coherence_floor=0.05,
    threshold_quantile=0.65,
    normal_step=1.0,
    eps=1e-8,
):
    """Extract amplitude maxima along normals fixed solely by the target."""
    field = _as_chw(field)
    target = _as_chw(target)
    target_amplitude, target_normal, target_coherence, _ = _structure_tensor(
        target,
        eps=eps,
    )
    if float(target_amplitude.max()) <= eps:
        return None
    target_active = (
        (target_amplitude >= active_ratio * target_amplitude.max())
        & (target_coherence >= coherence_floor)
    )
    if not target_active.any():
        return None
    threshold = float(np.quantile(target_amplitude[target_active], threshold_quantile))
    candidate_amplitude = ndimage.gaussian_filter(_amplitude(field), sigma=1.0, mode="nearest")
    yy, xx = np.mgrid[: candidate_amplitude.shape[0], : candidate_amplitude.shape[1]]
    normal_x, normal_y = target_normal
    plus = ndimage.map_coordinates(
        candidate_amplitude,
        [yy + normal_step * normal_y, xx + normal_step * normal_x],
        order=1,
        mode="nearest",
    )
    minus = ndimage.map_coordinates(
        candidate_amplitude,
        [yy - normal_step * normal_y, xx - normal_step * normal_x],
        order=1,
        mode="nearest",
    )
    ridge = (
        target_active
        & (candidate_amplitude >= threshold)
        & (candidate_amplitude >= plus)
        & (candidate_amplitude >= minus)
    )
    return skeletonize(ridge)


def symmetric_chamfer_distance(prediction_ridge, target_ridge):
    prediction_ridge = np.asarray(prediction_ridge, dtype=bool)
    target_ridge = np.asarray(target_ridge, dtype=bool)
    if prediction_ridge.shape != target_ridge.shape:
        raise ValueError("ridge masks must have identical shapes")
    if not prediction_ridge.any() or not target_ridge.any():
        return None
    prediction_distance = ndimage.distance_transform_edt(~prediction_ridge)
    target_distance = ndimage.distance_transform_edt(~target_ridge)
    return float(
        0.5
        * (
            target_distance[prediction_ridge].mean()
            + prediction_distance[target_ridge].mean()
        )
    )


def fragmentation_score(ridge):
    ridge = skeletonize(np.asarray(ridge, dtype=bool))
    pixel_count = int(ridge.sum())
    if pixel_count == 0:
        return None
    component_count = int(label(ridge, connectivity=2).max())
    return float(component_count / pixel_count)


def compute_wavefront_structure_metrics(prediction, target):
    prediction = _as_chw(prediction)
    target = _as_chw(target)
    if float(_amplitude(target).max()) <= 1e-8:
        return {
            "dtcwt_phase_error": None,
            "orientation_error_degrees": None,
            "ridge_chamfer_distance": None,
            "fragmentation_error": None,
        }
    target_ridge = extract_target_normal_ridge(target, target)
    prediction_ridge = extract_target_normal_ridge(prediction, target)
    chamfer = (
        None
        if target_ridge is None or prediction_ridge is None
        else symmetric_chamfer_distance(prediction_ridge, target_ridge)
    )
    target_fragmentation = (
        None if target_ridge is None else fragmentation_score(target_ridge)
    )
    prediction_fragmentation = (
        None if prediction_ridge is None else fragmentation_score(prediction_ridge)
    )
    fragmentation_error = (
        None
        if target_fragmentation is None or prediction_fragmentation is None
        else abs(prediction_fragmentation - target_fragmentation)
    )
    return {
        "dtcwt_phase_error": dtcwt_phase_error(prediction, target),
        "orientation_error_degrees": structure_tensor_orientation_error(
            prediction,
            target,
        ),
        "ridge_chamfer_distance": chamfer,
        "fragmentation_error": fragmentation_error,
    }


class StructureMetricAggregator:
    def __init__(self):
        self.values = defaultdict(list)
        self.valid_samples = 0
        self.invalid_samples = 0

    def update(self, metrics):
        valid = False
        for name, value in metrics.items():
            if value is None or not np.isfinite(value):
                continue
            self.values[name].append(float(value))
            valid = True
        if valid:
            self.valid_samples += 1
        else:
            self.invalid_samples += 1

    def summary(self):
        names = (
            "dtcwt_phase_error",
            "orientation_error_degrees",
            "ridge_chamfer_distance",
            "fragmentation_error",
        )
        payload = {
            name: (float(np.mean(self.values[name])) if self.values[name] else None)
            for name in names
        }
        payload["valid_counts"] = {name: len(self.values[name]) for name in names}
        payload["valid_samples"] = self.valid_samples
        payload["invalid_samples"] = self.invalid_samples
        return payload


__all__ = [
    "StructureMetricAggregator",
    "compute_wavefront_structure_metrics",
    "dtcwt_phase_error",
    "extract_target_normal_ridge",
    "fragmentation_score",
    "structure_tensor_orientation_error",
    "symmetric_chamfer_distance",
]
