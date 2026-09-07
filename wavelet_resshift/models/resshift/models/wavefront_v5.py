"""V5: bottleneck wavefront attention + timestep-gated direction bias.

Changes vs V4:
  1. bottleneck_wavefront_attention — applied after middle_block at the
     coarsest resolution; geometry is bilinearly resized to match.
  2. direction_logit is modulated by a zero-init adaLN-style gate derived
     from the timestep embedding, so the directional penalty is strong at
     large t (coarse structure) and fades at small t (fine detail).
  3. load_v4_state_dict — fills V5-only keys from init, loads V4 strictly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavefront_v4 import (
    UNetModelSwinWaveletV4,
    WavefrontGuidedOverlapAttention,
    WavefrontGeometryEncoder,
    JointWaveletBandMixer,
    resize_and_renormalize_geometry,
)
from .wavelet import haar_dwt2d, haar_iwt2d, denormalize_wavelet
from .basic_ops import linear


class TimestepDirectionGate(nn.Module):
    """Zero-init adaLN gate: scales direction_logit by sigmoid(linear(emb))."""

    def __init__(self, time_embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(time_embed_dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(emb))


class TemporalWaveletGate(nn.Module):
    """Fuse temporal frames while preserving band-major Haar coefficients.

    The diffusion state stores four wavelet bands first and frames inside each
    band. This module explicitly converts that layout to frame-major groups,
    applies one shared shallow encoder to every frame, and learns channel-wise
    frame weights from pooled features. A zero-initialized residual scale keeps
    the module an exact identity when loading an older checkpoint.
    """

    def __init__(
        self,
        temporal_window: int,
        channels_per_frame: int,
        hidden_channels: int = 0,
        reduction: int = 4,
    ):
        super().__init__()
        temporal_window = int(temporal_window)
        channels_per_frame = int(channels_per_frame)
        if temporal_window < 1:
            raise ValueError("temporal_window must be positive")
        if channels_per_frame < 1:
            raise ValueError("channels_per_frame must be positive")
        if reduction < 1:
            raise ValueError("reduction must be positive")

        self.temporal_window = temporal_window
        self.channels_per_frame = channels_per_frame
        self.frame_coeff_channels = 4 * channels_per_frame
        hidden_channels = int(hidden_channels or max(16, self.frame_coeff_channels * 2))
        gate_hidden = max(8, self.frame_coeff_channels // int(reduction))

        self.frame_encoder = nn.Sequential(
            nn.Conv2d(self.frame_coeff_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, self.frame_coeff_channels, kernel_size=1),
        )
        self.frame_gate = nn.Sequential(
            nn.Linear(self.frame_coeff_channels, gate_hidden),
            nn.SiLU(),
            nn.Linear(gate_hidden, self.frame_coeff_channels),
        )
        # Start as an exact identity so the temporal ablation can be initialized
        # from a single-frame/V4 checkpoint without a transient degradation.
        self.residual_scale = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.frame_gate[-1].weight)
        nn.init.zeros_(self.frame_gate[-1].bias)

    def _band_major_to_frame_major(self, coefficients: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = coefficients.shape
        expected = 4 * self.temporal_window * self.channels_per_frame
        if channels != expected:
            raise ValueError(
                "TemporalWaveletGate expects band-major coefficients with "
                f"{expected} channels, got {channels}"
            )
        return coefficients.reshape(
            batch,
            4,
            self.temporal_window,
            self.channels_per_frame,
            height,
            width,
        ).permute(0, 2, 1, 3, 4, 5).reshape(
            batch,
            self.temporal_window,
            self.frame_coeff_channels,
            height,
            width,
        )

    def _frame_major_to_band_major(self, features: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = features.shape
        if frames != self.temporal_window or channels != self.frame_coeff_channels:
            raise ValueError(
                "TemporalWaveletGate received an invalid frame-major tensor: "
                f"expected T={self.temporal_window}, C={self.frame_coeff_channels}; "
                f"got T={frames}, C={channels}"
            )
        return features.reshape(
            batch,
            self.temporal_window,
            4,
            self.channels_per_frame,
            height,
            width,
        ).permute(0, 2, 1, 3, 4, 5).reshape(
            batch,
            4 * self.temporal_window * self.channels_per_frame,
            height,
            width,
        )

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.ndim != 4:
            raise ValueError(
                "TemporalWaveletGate expects NCHW band-major coefficients, got "
                f"{tuple(coefficients.shape)}"
            )

        frame_features = self._band_major_to_frame_major(coefficients)
        batch, frames, channels, height, width = frame_features.shape
        encoded = self.frame_encoder(
            frame_features.reshape(batch * frames, channels, height, width)
        ).reshape(batch, frames, channels, height, width)

        pooled = encoded.mean(dim=(-2, -1))
        logits = self.frame_gate(pooled)
        weights = torch.softmax(logits.float(), dim=1).to(dtype=encoded.dtype)
        fused = (encoded * weights[..., None, None]).sum(dim=1, keepdim=True)
        enriched = encoded + fused
        output = frame_features + self.residual_scale.to(dtype=encoded.dtype) * (
            enriched - frame_features
        )
        return self._frame_major_to_band_major(output)


class UNetModelSwinWaveletV5(UNetModelSwinWaveletV4):
    """V4 + bottleneck wavefront attention + timestep-gated direction bias."""

    v5_state_prefixes = (
        "bottleneck_wavefront_attention",
        "encoder_direction_gate",
        "decoder_direction_gate",
        "bottleneck_direction_gate",
        "temporal_wavelet_gate",
    )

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
        enable_temporal_fusion: bool = False,
        temporal_window: int = 1,
        temporal_hidden_channels: int = 0,
        temporal_fusion_reduction: int = 4,
        **kwargs,
    ):
        super().__init__(
            *args,
            wavefront_num_heads=wavefront_num_heads,
            wavefront_window_size=wavefront_window_size,
            wavefront_overlap_ratio=wavefront_overlap_ratio,
            wavefront_active_ratio=wavefront_active_ratio,
            wavefront_coherence_floor=wavefront_coherence_floor,
            enable_joint_mixers=enable_joint_mixers,
            enable_wavefront_attention=enable_wavefront_attention,
            enable_direction_bias=enable_direction_bias,
            **kwargs,
        )
        self.enable_bottleneck_attention = bool(enable_bottleneck_attention)
        self.enable_direction_gate = bool(enable_direction_gate)
        self.enable_temporal_fusion = bool(enable_temporal_fusion)
        self.temporal_window = int(temporal_window)
        if self.temporal_window < 1:
            raise ValueError("temporal_window must be positive")

        bottleneck_channels = int(self.channel_mult[-1] * self.model_channels)
        time_embed_dim = self.model_channels * 4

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
        if self.enable_temporal_fusion:
            if self.temporal_window <= 1:
                raise ValueError(
                    "enable_temporal_fusion requires temporal_window > 1"
                )
            if self.wavelet_channels_per_band % self.temporal_window:
                raise ValueError(
                    "temporal_window must divide wavelet_channels_per_band: "
                    f"{self.temporal_window} does not divide "
                    f"{self.wavelet_channels_per_band}"
                )
            channels_per_frame = self.wavelet_channels_per_band // self.temporal_window
            self.temporal_wavelet_gate = TemporalWaveletGate(
                temporal_window=self.temporal_window,
                channels_per_frame=channels_per_frame,
                hidden_channels=temporal_hidden_channels,
                reduction=temporal_fusion_reduction,
            )
        else:
            self.temporal_wavelet_gate = nn.Identity()

        if not self.enable_bottleneck_attention:
            self.bottleneck_wavefront_attention.requires_grad_(False)
        if not self.enable_direction_gate:
            for m in (
                self.encoder_direction_gate,
                self.decoder_direction_gate,
                self.bottleneck_direction_gate,
            ):
                m.requires_grad_(False)

        # When both attention entry points are disabled the wavefront geometry
        # branch can never fire (forward() only builds `geometry` when one of the
        # attention flags is set), so its encoder and the timestep direction gates
        # receive no gradient. Freeze them so the branch is preserved in the
        # checkpoint (not deleted) yet does not trip DDP's unused-parameter
        # reducer during multi-GPU training.
        if not (self.enable_wavefront_attention or self.enable_bottleneck_attention):
            self.wavefront_encoder.requires_grad_(False)
            for m in (
                self.encoder_direction_gate,
                self.decoder_direction_gate,
                self.bottleneck_direction_gate,
            ):
                m.requires_grad_(False)

    def load_v4_state_dict(self, state_dict):
        current = self.state_dict()
        augmented = dict(state_dict)
        added_v5_keys = []
        for key, value in current.items():
            if key not in augmented and key.startswith(self.v5_state_prefixes):
                augmented[key] = value
                added_v5_keys.append(key)
        incompatible = self.load_state_dict(augmented, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"V4 checkpoint incompatible: missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        return {"added_v5_keys": sorted(added_v5_keys)}

    def load_v3_state_dict(self, state_dict):
        """Import V3 weights while retaining initialized V4/V5 branches."""
        current = self.state_dict()
        augmented = dict(state_dict)
        added_v5_keys = []
        for key, value in current.items():
            if key not in augmented and key.startswith(self.v5_state_prefixes):
                augmented[key] = value
                added_v5_keys.append(key)
        report = super().load_v3_state_dict(augmented)
        report["added_v5_keys"] = sorted(added_v5_keys)
        return report

    def _direction_scale(self, gate_module, embedding):
        """Per-sample gate in [0,1] from timestep embedding; None if disabled.

        Zero-init proj → sigmoid(0) = 0.5 at start, so the directional penalty
        begins at half strength and the gate learns its t-dependence. Does NOT
        mutate direction_logit (that would accumulate across forwards)."""
        if not self.enable_direction_gate:
            return None
        return gate_module(embedding.float()).squeeze(-1)  # [B]

    def forward(self, x, timesteps, lq=None, mask=None):
        from .unet import timestep_embedding

        coefficient_channels = 4 * self.wavelet_channels_per_band
        x_dtype = x.dtype
        x = self.noisy_band_stem(x)
        if self.enable_temporal_fusion:
            x = self.temporal_wavelet_gate(x)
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
            if self.enable_temporal_fusion:
                physical = self.temporal_wavelet_gate(physical)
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
    "TimestepDirectionGate",
    "TemporalWaveletGate",
    "UNetModelSwinWaveletV5",
]
