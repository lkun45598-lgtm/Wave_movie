"""Wavefront-guided wavelet-domain ResShift denoiser (single unified model).

This module defines the complete super-resolution denoiser used by the project:
a Swin-UNet ResShift backbone that operates in a one-level Haar wavelet space and
is guided by a parameter-free wavefront-geometry prior extracted from the LR
three-component field.

Public diffusion / LQ tensor shapes are unchanged from the plain wavelet backbone
(12 coefficient channels, 18 LQ channels). The geometry path is deliberately
parameter-free and detached: it derives a stable, target-independent local
wavefront normal and coherence from the de-standardized physical LR field, so the
denoiser cannot game the guide.

Guidance components:
  * Joint wavelet-band mixers (noisy / lq / prediction) — learn cross-component,
    cross-band corrections from an identity start.
  * Wavefront geometry encoder — structure-tensor normals + coherence.
  * Overlapping wavefront-guided attention at the trunk resolution (encoder and
    shifted decoder) and at the bottleneck (coarsest) resolution.
  * Timestep-gated direction bias — a zero-init adaLN gate scales the directional
    penalty so it is strong at large t (coarse structure) and fades at small t
    (fine detail).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .basic_ops import linear, timestep_embedding, zero_module
from .unet import UNetModelSwinWavelet
from .wavelet import denormalize_wavelet, haar_iwt2d


# --------------------------------------------------------------------------- #
# Geometry helpers (fixed, parameter-free)
# --------------------------------------------------------------------------- #
def gaussian_kernel_2d(kernel_size: int, sigma: float) -> torch.Tensor:
    """Return a normalized square Gaussian kernel in float32."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    coordinates = torch.arange(kernel_size, dtype=torch.float32)
    coordinates = coordinates - (kernel_size - 1) / 2
    gaussian = torch.exp(-0.5 * (coordinates / float(sigma)).square())
    gaussian = gaussian / gaussian.sum()
    return gaussian[:, None] * gaussian[None, :]


def centered_gradients(field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute fixed centered x/y derivatives with replicated boundaries."""
    if field.ndim != 4:
        raise ValueError(f"field must be BCHW, got shape {tuple(field.shape)}")
    padded_x = F.pad(field, (1, 1, 0, 0), mode="replicate")
    padded_y = F.pad(field, (0, 0, 1, 1), mode="replicate")
    grad_x = 0.5 * (padded_x[..., 2:] - padded_x[..., :-2])
    grad_y = 0.5 * (padded_y[..., 2:, :] - padded_y[..., :-2, :])
    return grad_x, grad_y


def _canonicalize_normal(normal: torch.Tensor) -> torch.Tensor:
    """Resolve the arbitrary eigenvector sign without changing orientation."""
    use_x = normal[..., 0].abs() >= normal[..., 1].abs()
    pivot = torch.where(use_x, normal[..., 0], normal[..., 1])
    sign = torch.where(pivot < 0, -torch.ones_like(pivot), torch.ones_like(pivot))
    return normal * sign[..., None]


def resize_and_renormalize_geometry(
    geometry: torch.Tensor,
    output_size: Sequence[int],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Resize ``(normal_x, normal_y, coherence)`` and restore unit normals."""
    if geometry.ndim != 4 or geometry.shape[1] != 3:
        raise ValueError("geometry must have shape [B, 3, H, W]")
    output_size = tuple(int(value) for value in output_size)
    if len(output_size) != 2 or min(output_size) <= 0:
        raise ValueError("output_size must contain two positive integers")

    resized = F.interpolate(
        geometry,
        size=output_size,
        mode="bilinear",
        align_corners=False,
    )
    coherence = resized[:, 2:3].clamp(0.0, 1.0)
    normal = resized[:, :2]
    normal_norm = torch.linalg.vector_norm(normal, dim=1, keepdim=True)
    valid = (coherence > 0) & (normal_norm > eps)
    normal = torch.where(valid, normal / normal_norm.clamp_min(eps), 0.0)
    coherence = torch.where(valid, coherence, 0.0)
    return torch.cat((normal, coherence), dim=1)


# --------------------------------------------------------------------------- #
# Learnable building blocks
# --------------------------------------------------------------------------- #
class JointWaveletBandMixer(nn.Module):
    """Learn cross-component/cross-band corrections from an identity start."""

    def __init__(self, channels: int = 12, hidden_channels: int = 48):
        super().__init__()
        if channels <= 0 or hidden_channels <= 0:
            raise ValueError("channels and hidden_channels must be positive")
        self.in_proj = nn.Conv2d(channels, hidden_channels, kernel_size=1)
        self.spatial = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
        )
        self.out_proj = zero_module(
            nn.Conv2d(hidden_channels, channels, kernel_size=1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.in_proj(inputs)
        residual = self.spatial(residual)
        residual = F.silu(residual)
        return inputs + self.out_proj(residual)


class WavefrontGeometryEncoder(nn.Module):
    """Extract local wavefront normals and structure-tensor coherence."""

    def __init__(
        self,
        smooth_kernel_size: int = 5,
        smooth_sigma: float = 1.0,
        active_ratio: float = 0.05,
        coherence_floor: float = 0.05,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not 0 <= active_ratio <= 1:
            raise ValueError("active_ratio must lie in [0, 1]")
        if not 0 <= coherence_floor <= 1:
            raise ValueError("coherence_floor must lie in [0, 1]")
        if eps <= 0:
            raise ValueError("eps must be positive")

        self.active_ratio = float(active_ratio)
        self.coherence_floor = float(coherence_floor)
        self.eps = float(eps)
        kernel = gaussian_kernel_2d(smooth_kernel_size, smooth_sigma)
        self.register_buffer("smooth_kernel", kernel[None, None])

    def _smooth(self, field: torch.Tensor) -> torch.Tensor:
        padding = self.smooth_kernel.shape[-1] // 2
        padded = F.pad(field, (padding,) * 4, mode="replicate")
        kernel = self.smooth_kernel.to(device=field.device, dtype=field.dtype)
        return F.conv2d(padded, kernel)

    def forward(
        self,
        pixel_field: torch.Tensor,
        output_size: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if pixel_field.ndim != 4:
            raise ValueError(
                f"pixel_field must be BCHW, got shape {tuple(pixel_field.shape)}"
            )
        if pixel_field.shape[1] != 3:
            raise ValueError(
                "pixel_field must contain the three physical components Vx/Vy/Vz"
            )

        # CUDA autocast also downcasts the Gaussian conv2d output. Keep the
        # complete structure-tensor path in fp32, not only its input cast.
        with torch.amp.autocast(pixel_field.device.type, enabled=False):
            field = pixel_field.float()
            amplitude = torch.sqrt(field.square().sum(dim=1, keepdim=True) + self.eps**2)
            grad_x, grad_y = centered_gradients(amplitude)
            jxx = self._smooth(grad_x.square())
            jxy = self._smooth(grad_x * grad_y)
            jyy = self._smooth(grad_y.square())

            tensor = torch.stack(
                (jxx[:, 0], jxy[:, 0], jxy[:, 0], jyy[:, 0]),
                dim=-1,
            ).reshape(field.shape[0], field.shape[2], field.shape[3], 2, 2)
            eigenvalues, eigenvectors = torch.linalg.eigh(tensor)
            normal = _canonicalize_normal(eigenvectors[..., 1])
            coherence = (eigenvalues[..., 1] - eigenvalues[..., 0]) / (
                eigenvalues.sum(dim=-1) + self.eps
            )
            coherence = coherence.clamp(0.0, 1.0)

            peak_amplitude = amplitude[:, 0].amax(dim=(-2, -1), keepdim=True)
            active = amplitude[:, 0] >= self.active_ratio * peak_amplitude
            reliable = active & (coherence >= self.coherence_floor)
            coherence = torch.where(reliable, coherence, 0.0)
            normal = torch.where(reliable[..., None], normal, 0.0)

            geometry = torch.cat(
                (normal.permute(0, 3, 1, 2), coherence[:, None]),
                dim=1,
            )
            if output_size is not None:
                geometry = resize_and_renormalize_geometry(
                    geometry,
                    output_size,
                    eps=self.eps,
                )
        return geometry.detach()


class TimestepDirectionGate(nn.Module):
    """Zero-init adaLN gate: scales direction_logit by sigmoid(linear(emb))."""

    def __init__(self, time_embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(time_embed_dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(emb))


class WavefrontGuidedOverlapAttention(nn.Module):
    """Overlapping local attention biased along coherent wavefront tangents.

    Queries tile the feature map without overlap, while keys and values include
    a surrounding neighborhood. The directional term penalizes displacement
    across the local wavefront normal and is therefore invariant to the
    eigenvector's sign. The output projection starts at zero so the complete
    block is an exact identity when freshly initialized.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 3,
        window_size: int = 8,
        overlap_ratio: float = 0.5,
        shift_size: int = 0,
    ):
        super().__init__()
        if channels <= 0 or num_heads <= 0 or channels % num_heads != 0:
            raise ValueError("channels must be positive and divisible by num_heads")
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if not 0 <= overlap_ratio <= 1:
            raise ValueError("overlap_ratio must lie in [0, 1]")
        if shift_size not in (0, window_size // 2):
            raise ValueError("shift_size must be 0 or window_size // 2")

        overlap_pixels = int(round(window_size * overlap_ratio))
        if overlap_pixels % 2:
            raise ValueError(
                "window_size * overlap_ratio must round to an even pixel count"
            )
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = channels // num_heads
        self.window_size = int(window_size)
        self.overlap_pixels = overlap_pixels
        self.key_window_size = window_size + overlap_pixels
        self.neighborhood_padding = overlap_pixels // 2
        self.shift_size = int(shift_size)
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.out_proj = zero_module(nn.Conv2d(channels, channels, kernel_size=1))

        query_tokens = window_size**2
        key_tokens = self.key_window_size**2
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(num_heads, query_tokens, key_tokens)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        initial_strength = torch.tensor(0.1, dtype=torch.float32)
        self.direction_logit = nn.Parameter(
            torch.log(torch.expm1(initial_strength))
        )

        query_y, query_x = torch.meshgrid(
            torch.arange(window_size, dtype=torch.float32),
            torch.arange(window_size, dtype=torch.float32),
            indexing="ij",
        )
        key_coordinates = torch.arange(
            -self.neighborhood_padding,
            window_size + self.neighborhood_padding,
            dtype=torch.float32,
        )
        key_y, key_x = torch.meshgrid(
            key_coordinates,
            key_coordinates,
            indexing="ij",
        )
        query_coordinates = torch.stack((query_x.flatten(), query_y.flatten()), -1)
        key_coordinates = torch.stack((key_x.flatten(), key_y.flatten()), -1)
        offsets = key_coordinates[None] - query_coordinates[:, None]
        offsets = offsets / max(float(self.key_window_size - 1), 1.0)
        self.register_buffer("relative_offsets", offsets, persistent=False)

    @staticmethod
    def direction_penalty(normal: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Squared normal displacement; tangential displacement costs zero."""
        normal = normal.float()
        offset = offset.float()
        normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(
            1e-12
        )
        return (normal * offset).sum(dim=-1).square()

    def _pad_noncyclic(
        self,
        features: torch.Tensor,
        geometry: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        height, width = features.shape[-2:]
        top = left = self.shift_size
        bottom = (-height - top) % self.window_size
        right = (-width - left) % self.window_size
        padding = (left, right, top, bottom)
        return (
            F.pad(features, padding),
            F.pad(geometry, padding),
            (height, width),
        )

    def _window_projection(
        self,
        projected: torch.Tensor,
        kernel_size: int,
        padding: int,
    ) -> torch.Tensor:
        windows = F.unfold(
            projected,
            kernel_size=kernel_size,
            stride=self.window_size,
            padding=padding,
        )
        batch, _, num_windows = windows.shape
        tokens = kernel_size**2
        return windows.reshape(
            batch,
            self.num_heads,
            self.head_dim,
            tokens,
            num_windows,
        ).permute(0, 4, 1, 3, 2)

    def forward(
        self,
        features: torch.Tensor,
        geometry: torch.Tensor,
        direction_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError(
                f"features must have shape [B, {self.channels}, H, W], got "
                f"{tuple(features.shape)}"
            )
        if geometry.ndim != 4 or geometry.shape[:2] != (features.shape[0], 3):
            raise ValueError("geometry must have shape [B, 3, H, W]")
        if geometry.shape[-2:] != features.shape[-2:]:
            geometry = resize_and_renormalize_geometry(
                geometry.float(),
                features.shape[-2:],
            ).to(dtype=features.dtype)
        if not torch.isfinite(features).all() or not torch.isfinite(geometry).all():
            raise ValueError("features and geometry must be finite")

        padded, padded_geometry, original_size = self._pad_noncyclic(
            features,
            geometry,
        )
        query = self._window_projection(
            self.q_proj(padded),
            kernel_size=self.window_size,
            padding=0,
        )
        key = self._window_projection(
            self.k_proj(padded),
            kernel_size=self.key_window_size,
            padding=self.neighborhood_padding,
        )
        value = self._window_projection(
            self.v_proj(padded),
            kernel_size=self.key_window_size,
            padding=self.neighborhood_padding,
        )
        if query.shape[1] != key.shape[1]:
            raise RuntimeError("query and key/value window counts do not match")

        logits = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        logits = logits + self.relative_position_bias_table[None, None].to(
            dtype=logits.dtype
        )

        geometry_windows = F.unfold(
            padded_geometry.float(),
            kernel_size=self.window_size,
            stride=self.window_size,
        )
        batch, _, num_windows = geometry_windows.shape
        query_tokens = self.window_size**2
        geometry_windows = geometry_windows.reshape(
            batch,
            3,
            query_tokens,
            num_windows,
        ).permute(0, 3, 2, 1)
        normal = geometry_windows[..., :2]
        coherence = geometry_windows[..., 2:3].clamp(0.0, 1.0)
        normal_distance = torch.einsum(
            "bnqi,qki->bnqk",
            normal,
            self.relative_offsets,
        ).square()
        if getattr(self, "enable_direction_bias", True):
            direction_bias = -F.softplus(self.direction_logit) * coherence * normal_distance
            if direction_scale is not None:
                # per-sample timestep gate: [B] -> broadcast over [B, win, q, k]
                scale = direction_scale.to(dtype=direction_bias.dtype).reshape(-1, 1, 1, 1)
                direction_bias = direction_bias * scale
            logits = logits + direction_bias[:, :, None].to(dtype=logits.dtype)

        attention = torch.softmax(logits.float(), dim=-1).to(dtype=value.dtype)
        attended = torch.matmul(attention, value)
        attended = attended.permute(0, 2, 4, 3, 1).reshape(
            batch,
            self.channels * query_tokens,
            num_windows,
        )
        attended = F.fold(
            attended,
            output_size=padded.shape[-2:],
            kernel_size=self.window_size,
            stride=self.window_size,
        )
        attended = self.out_proj(attended)

        height, width = original_size
        top = left = self.shift_size
        attended = attended[..., top : top + height, left : left + width]
        if attended.shape != features.shape:
            raise RuntimeError(
                "attention crop produced an invalid shape: "
                f"expected {tuple(features.shape)}, got {tuple(attended.shape)}"
            )
        return features + attended


# --------------------------------------------------------------------------- #
# Unified denoiser
# --------------------------------------------------------------------------- #
class WaveletWavefrontUNet(UNetModelSwinWavelet):
    """Swin-UNet ResShift denoiser with full wavefront guidance.

    Adds, on top of the plain wavelet Swin-UNet:
      * joint wavelet-band mixers (noisy / lq / prediction);
      * a parameter-free wavefront-geometry encoder;
      * overlapping wavefront-guided attention at the trunk resolution
        (``encoder_wavefront_attention`` / shifted ``decoder_wavefront_attention``)
        and at the bottleneck (``bottleneck_wavefront_attention``);
      * timestep-gated direction bias (``*_direction_gate``).

    Public diffusion / LQ tensor shapes are unchanged (12 coefficient channels,
    18 LQ channels); geometry is derived internally from the de-standardized
    physical LQ coefficients, so the data pipeline and conditioning convolutions
    are identical to the plain backbone.
    """

    def __init__(
        self,
        *args,
        wavefront_num_heads: int = 3,
        wavefront_window_size: int = 8,
        wavefront_overlap_ratio: float = 0.5,
        wavefront_active_ratio: float = 0.05,
        wavefront_coherence_floor: float = 0.05,
        enable_joint_mixers: bool = True,
        enable_wavefront_attention: bool = True,
        enable_direction_bias: bool = True,
        enable_bottleneck_attention: bool = True,
        enable_direction_gate: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.enable_joint_mixers = bool(enable_joint_mixers)
        self.enable_wavefront_attention = bool(enable_wavefront_attention)
        self.enable_direction_bias = bool(enable_direction_bias)
        self.enable_bottleneck_attention = bool(enable_bottleneck_attention)
        self.enable_direction_gate = bool(enable_direction_gate)

        coefficient_channels = 4 * self.wavelet_channels_per_band
        trunk_channels = int(self.channel_mult[0] * self.model_channels)
        bottleneck_channels = int(self.channel_mult[-1] * self.model_channels)
        time_embed_dim = self.model_channels * 4

        # Joint wavelet-band mixers.
        self.noisy_joint_mixer = JointWaveletBandMixer(coefficient_channels)
        self.lq_joint_mixer = JointWaveletBandMixer(coefficient_channels)
        self.prediction_joint_mixer = JointWaveletBandMixer(coefficient_channels)

        # Geometry prior + trunk-resolution wavefront attention.
        self.wavefront_encoder = WavefrontGeometryEncoder(
            active_ratio=wavefront_active_ratio,
            coherence_floor=wavefront_coherence_floor,
        )
        self.encoder_wavefront_attention = WavefrontGuidedOverlapAttention(
            trunk_channels,
            num_heads=wavefront_num_heads,
            window_size=wavefront_window_size,
            overlap_ratio=wavefront_overlap_ratio,
            shift_size=0,
        )
        self.decoder_wavefront_attention = WavefrontGuidedOverlapAttention(
            trunk_channels,
            num_heads=wavefront_num_heads,
            window_size=wavefront_window_size,
            overlap_ratio=wavefront_overlap_ratio,
            shift_size=wavefront_window_size // 2,
        )

        # Bottleneck-resolution wavefront attention + timestep direction gates.
        self.bottleneck_wavefront_attention = WavefrontGuidedOverlapAttention(
            bottleneck_channels,
            num_heads=wavefront_num_heads,
            window_size=wavefront_window_size,
            overlap_ratio=wavefront_overlap_ratio,
            shift_size=0,
        )
        self.encoder_direction_gate = TimestepDirectionGate(time_embed_dim)
        self.decoder_direction_gate = TimestepDirectionGate(time_embed_dim)
        self.bottleneck_direction_gate = TimestepDirectionGate(time_embed_dim)

        # Optional freezes (keep parameters present for a stable state_dict).
        if not self.enable_joint_mixers:
            for module in (
                self.noisy_joint_mixer,
                self.lq_joint_mixer,
                self.prediction_joint_mixer,
            ):
                module.requires_grad_(False)
        if not self.enable_wavefront_attention:
            self.encoder_wavefront_attention.requires_grad_(False)
            self.decoder_wavefront_attention.requires_grad_(False)
        elif not self.enable_direction_bias:
            self.encoder_wavefront_attention.direction_logit.requires_grad_(False)
            self.decoder_wavefront_attention.direction_logit.requires_grad_(False)
        if not self.enable_bottleneck_attention:
            self.bottleneck_wavefront_attention.requires_grad_(False)
        if not self.enable_direction_gate:
            for module in (
                self.encoder_direction_gate,
                self.decoder_direction_gate,
                self.bottleneck_direction_gate,
            ):
                module.requires_grad_(False)

    def _physical_lq_pixels(self, coefficients: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "wavelet_mean") or not hasattr(self, "wavelet_std"):
            raise RuntimeError(
                "wavelet_mean and wavelet_std buffers are required before forward"
            )
        physical = denormalize_wavelet(
            coefficients.float(),
            self.wavelet_mean,
            self.wavelet_std,
        )
        return haar_iwt2d(physical)

    def _direction_scale(self, gate_module, embedding):
        """Per-sample gate in [0,1] from timestep embedding; None if disabled.

        Zero-init proj -> sigmoid(0) = 0.5 at start, so the directional penalty
        begins at half strength and the gate learns its t-dependence. Does NOT
        mutate direction_logit (that would accumulate across forwards)."""
        if not self.enable_direction_gate:
            return None
        return gate_module(embedding.float()).squeeze(-1)  # [B]

    def forward(self, x, timesteps, lq=None, mask=None):
        coefficient_channels = 4 * self.wavelet_channels_per_band
        x_dtype = x.dtype
        x = self.noisy_band_stem(x)
        if self.enable_joint_mixers:
            x = self.noisy_joint_mixer(x)

        geometry = None
        if lq is not None:
            if lq.shape[1] != self.lq_channels:
                raise ValueError(f"Expected {self.lq_channels} LQ channels, got {lq.shape[1]}")
            if self.enable_wavefront_attention or self.enable_bottleneck_attention:
                geometry = self.wavefront_encoder(
                    self._physical_lq_pixels(lq[:, :coefficient_channels])
                )
            physical = self.lq_band_stem(lq[:, :coefficient_channels])
            if self.enable_joint_mixers:
                physical = self.lq_joint_mixer(physical)
            auxiliary = lq[:, coefficient_channels:]
            if self.auxiliary_stem is not None:
                auxiliary = auxiliary + self.auxiliary_stem(auxiliary)
            lq = torch.cat((physical, auxiliary), dim=1)

        hidden_states = []
        embedding = self.time_embed(
            timestep_embedding(timesteps, self.model_channels)
        ).type(self.dtype)

        if lq is not None:
            if not self.cond_lq:
                raise ValueError("LQ conditioning supplied to unconditional model")
            if mask is not None:
                if not self.cond_mask:
                    raise ValueError("mask conditioning is disabled")
                lq = torch.cat((lq, mask), dim=1)
            lq = self.feature_extractor(lq.type(self.dtype))
            x = torch.cat((x, lq), dim=1)

        hidden = x.type(self.dtype)
        for index, module in enumerate(self.input_blocks):
            hidden = module(hidden, embedding)
            if index == 0 and geometry is not None and self.enable_wavefront_attention:
                self.encoder_wavefront_attention.enable_direction_bias = self.enable_direction_bias
                hidden = self.encoder_wavefront_attention(
                    hidden,
                    geometry,
                    direction_scale=self._direction_scale(
                        self.encoder_direction_gate, embedding
                    ),
                )
            hidden_states.append(hidden)

        hidden = self.middle_block(hidden, embedding)

        if geometry is not None and self.enable_bottleneck_attention:
            geo_bn = resize_and_renormalize_geometry(geometry, hidden.shape[-2:])
            self.bottleneck_wavefront_attention.enable_direction_bias = self.enable_direction_bias
            hidden = self.bottleneck_wavefront_attention(
                hidden,
                geo_bn,
                direction_scale=self._direction_scale(
                    self.bottleneck_direction_gate, embedding
                ),
            )

        for module in self.output_blocks:
            hidden = torch.cat((hidden, hidden_states.pop()), dim=1)
            hidden = module(hidden, embedding)

        if geometry is not None and self.enable_wavefront_attention:
            self.decoder_wavefront_attention.enable_direction_bias = self.enable_direction_bias
            hidden = self.decoder_wavefront_attention(
                hidden,
                geometry,
                direction_scale=self._direction_scale(
                    self.decoder_direction_gate, embedding
                ),
            )

        prediction = self.out(hidden.type(x_dtype))
        if self.enable_joint_mixers:
            prediction = self.prediction_joint_mixer(prediction)
        return prediction


__all__ = [
    "WaveletWavefrontUNet",
    "TimestepDirectionGate",
    "JointWaveletBandMixer",
    "WavefrontGeometryEncoder",
    "WavefrontGuidedOverlapAttention",
    "centered_gradients",
    "gaussian_kernel_2d",
    "resize_and_renormalize_geometry",
]
