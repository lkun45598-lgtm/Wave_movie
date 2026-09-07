"""Phase, wavefront-structure, and polarization losses for PCWG-ResShift."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_wavelets import DTCWTForward
    _DTCWT_IMPORT_ERROR = None
except ImportError as error:
    # DTCWT is only needed when the phase loss is enabled. Keep the other
    # wavefront losses and trainer registration usable without this optional
    # dependency (notably with setuptools versions that removed pkg_resources).
    DTCWTForward = None
    _DTCWT_IMPORT_ERROR = error

from models.resshift.models.wavefront_v4 import (
    centered_gradients,
    gaussian_kernel_2d,
)


def _validate_physical_pair(prediction: torch.Tensor, target: torch.Tensor) -> None:
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {prediction.shape} != {target.shape}"
        )
    if prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("prediction and target must have shape [B, 3, H, W]")


def _connected_zero(prediction: torch.Tensor) -> torch.Tensor:
    return prediction.sum() * 0.0


def delayed_linear_warmup(epoch: int, delay: int = 5, duration: int = 15) -> float:
    """Return a delayed, inclusive linear ramp from zero to one."""
    if delay < 0:
        raise ValueError("delay must be nonnegative")
    if duration <= 0:
        raise ValueError("duration must be positive")
    if epoch < delay:
        return 0.0
    return min(1.0, (epoch - delay + 1) / float(duration))


class DTCWTPhaseLoss(nn.Module):
    """Target-amplitude-weighted local complex phase discrepancy."""

    def __init__(self, active_ratio: float = 0.05, eps: float = 1e-8):
        super().__init__()
        if DTCWTForward is None:
            raise RuntimeError(
                "DTCWTPhaseLoss requires pytorch_wavelets and its optional "
                "dependencies; install a compatible pytorch-wavelets environment."
            ) from _DTCWT_IMPORT_ERROR
        if not 0 <= active_ratio <= 1:
            raise ValueError("active_ratio must lie in [0, 1]")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.active_ratio = float(active_ratio)
        self.eps = float(eps)
        self.transform = DTCWTForward(
            J=1,
            biort="near_sym_a",
            qshift="qshift_a",
            mode="symmetric",
        )

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_physical_pair(prediction, target)
        # DTCWT filtering is run in fp32 for AMP stability. Only the target
        # defines activity and weighting, and those tensors are detached.
        _, prediction_highpasses = self.transform(prediction.float())
        with torch.no_grad():
            _, target_highpasses = self.transform(target.float())

        total = _connected_zero(prediction)
        total_weight = target.new_zeros((), dtype=torch.float32)
        for prediction_complex, target_complex in zip(
            prediction_highpasses,
            target_highpasses,
        ):
            target_complex = target_complex.detach()
            target_amplitude = torch.linalg.vector_norm(target_complex, dim=-1)
            peak = target_amplitude.amax(dim=(-2, -1), keepdim=True)
            active = (peak > self.eps) & (
                target_amplitude >= self.active_ratio * peak
            )
            weight = torch.where(active, target_amplitude, 0.0).detach()
            if not bool(active.any()):
                continue

            cosine = F.cosine_similarity(
                prediction_complex,
                target_complex,
                dim=-1,
                eps=self.eps,
            ).clamp(-1.0, 1.0)
            total = total + ((1.0 - cosine) * weight).sum()
            total_weight = total_weight + weight.sum()
        if float(total_weight) == 0.0:
            return _connected_zero(prediction)
        return total / total_weight.clamp_min(self.eps)


class WavefrontCoherenceLoss(nn.Module):
    """Compare sign-invariant structure-tensor anisotropy descriptors."""

    def __init__(
        self,
        active_ratio: float = 0.05,
        smooth_kernel_size: int = 5,
        smooth_sigma: float = 1.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        if not 0 <= active_ratio <= 1:
            raise ValueError("active_ratio must lie in [0, 1]")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.active_ratio = float(active_ratio)
        self.eps = float(eps)
        kernel = gaussian_kernel_2d(smooth_kernel_size, smooth_sigma)
        self.register_buffer("smooth_kernel", kernel[None, None])

    def _smooth(self, tensor: torch.Tensor) -> torch.Tensor:
        padding = self.smooth_kernel.shape[-1] // 2
        tensor = F.pad(tensor, (padding,) * 4, mode="replicate")
        return F.conv2d(
            tensor,
            self.smooth_kernel.to(device=tensor.device, dtype=tensor.dtype),
        )

    def _descriptor(self, field: torch.Tensor):
        amplitude = torch.sqrt(field.float().square().sum(1, keepdim=True) + self.eps**2)
        grad_x, grad_y = centered_gradients(amplitude)
        jxx = self._smooth(grad_x.square())
        jxy = self._smooth(grad_x * grad_y)
        jyy = self._smooth(grad_y.square())
        trace = jxx + jyy
        # (cos 2theta, sin 2theta) scaled by coherence. This simultaneously
        # represents anisotropy and unoriented normal direction without an
        # unstable eigenvector sign choice.
        descriptor = torch.cat((jxx - jyy, 2.0 * jxy), dim=1) / trace.clamp_min(
            self.eps
        )
        return descriptor, trace

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_physical_pair(prediction, target)
        prediction_descriptor, _ = self._descriptor(prediction)
        with torch.no_grad():
            target_descriptor, target_energy = self._descriptor(target)
            peak = target_energy.amax(dim=(-2, -1), keepdim=True)
            active = (peak > self.eps) & (
                target_energy >= self.active_ratio * peak
            )
            weight = torch.where(active, target_energy, 0.0)
        if not bool(active.any()):
            return _connected_zero(prediction)
        error = (prediction_descriptor - target_descriptor.detach()).abs().mean(
            dim=1,
            keepdim=True,
        )
        return (error * weight).sum() / weight.sum().clamp_min(self.eps)


class PolarizationConsistencyLoss(nn.Module):
    """Preserve the signed local direction of the Vx/Vy/Vz vector field."""

    def __init__(self, active_ratio: float = 0.05, eps: float = 1e-8):
        super().__init__()
        if not 0 <= active_ratio <= 1:
            raise ValueError("active_ratio must lie in [0, 1]")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.active_ratio = float(active_ratio)
        self.eps = float(eps)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_physical_pair(prediction, target)
        with torch.no_grad():
            target_amplitude = torch.linalg.vector_norm(target.float(), dim=1)
            peak = target_amplitude.amax(dim=(-2, -1), keepdim=True)
            active = (peak > self.eps) & (
                target_amplitude >= self.active_ratio * peak
            )
            weight = torch.where(active, target_amplitude, 0.0)
        if not bool(active.any()):
            return _connected_zero(prediction)

        cosine = F.cosine_similarity(
            prediction.float(),
            target.float(),
            dim=1,
            eps=self.eps,
        ).clamp(-1.0, 1.0)
        return ((1.0 - cosine) * weight).sum() / weight.sum().clamp_min(self.eps)


__all__ = [
    "DTCWTPhaseLoss",
    "PolarizationConsistencyLoss",
    "WavefrontCoherenceLoss",
    "delayed_linear_warmup",
]
