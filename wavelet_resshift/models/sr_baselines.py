"""Compact supervised SR baselines used for the seismic wavefield study.

These are task-adapted implementations of the EDSR, RCAN, MWCNN, D2UNet,
and SwinIR model families.  They intentionally share the project's NHWC
interface and produce a deterministic fourfold spatial reconstruction.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .resshift.models.wavelet import haar_dwt2d, haar_iwt2d


def _nchw_input(x: torch.Tensor, channels: int) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"SR baseline expects NHWC input, got shape {tuple(x.shape)}")
    if x.shape[1] == channels and x.shape[-1] != channels:
        raise ValueError(f"SR baseline expects NHWC input, got shape {tuple(x.shape)}")
    if x.shape[-1] != channels:
        raise ValueError(
            f"SR baseline expects {channels} input channels, got {x.shape[-1]}"
        )
    return x.permute(0, 3, 1, 2).contiguous()


def _nhwc_output(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 1).contiguous()


def _skip_projection(in_channels: int, out_channels: int) -> nn.Module:
    if in_channels == out_channels:
        return nn.Identity()
    return nn.Conv2d(in_channels, out_channels, kernel_size=1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, residual_scale: float = 0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.residual_scale = float(residual_scale)

    def forward(self, x):
        return x + self.residual_scale * self.body(x)


class EDSR(nn.Module):
    """Enhanced Deep Residual Network style supervised SR baseline."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", args.get("init_features", 32)))
        blocks = int(args.get("num_blocks", 16))
        self.head = nn.Conv2d(self.in_channels, features, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(features) for _ in range(blocks)])
        self.body_tail = nn.Conv2d(features, features, 3, padding=1)
        self.tail = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        features = self.head(base)
        features = features + self.body_tail(self.body(features))
        return _nhwc_output(self.skip(base) + self.tail(features))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.mlp(self.pool(x))


class RCAB(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            ChannelAttention(channels, reduction),
        )

    def forward(self, x):
        return x + 0.1 * self.body(x)


class RCAN(nn.Module):
    """Residual Channel Attention Network style SR baseline."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", 32))
        groups = int(args.get("num_groups", 4))
        blocks = int(args.get("num_blocks", 4))
        reduction = int(args.get("reduction", 16))
        self.head = nn.Conv2d(self.in_channels, features, 3, padding=1)
        self.groups = nn.ModuleList(
            [nn.Sequential(*[RCAB(features, reduction) for _ in range(blocks)]) for _ in range(groups)]
        )
        self.group_tail = nn.Conv2d(features, features, 3, padding=1)
        self.tail = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        features = self.head(base)
        trunk = features
        for group in self.groups:
            trunk = group(trunk)
        features = features + self.group_tail(trunk)
        return _nhwc_output(self.skip(base) + self.tail(features))


class MWCNN(nn.Module):
    """Multi-level wavelet CNN style baseline using the repository Haar DWT."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", 32))
        blocks = int(args.get("num_blocks", 8))
        self.stem = nn.Conv2d(self.in_channels * 4, features, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(features) for _ in range(blocks)])
        self.head = nn.Conv2d(features, self.out_channels * 4, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        coefficients = haar_dwt2d(base)
        coefficients = self.stem(coefficients)
        coefficients = self.body(coefficients)
        residual = haar_iwt2d(self.head(coefficients))
        return _nhwc_output(self.skip(base) + residual)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(max(1, min(8, out_channels)), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(max(1, min(8, out_channels)), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class D2UNet(nn.Module):
    """Dual-decoder U-Net style baseline for seismic SR."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", 16))
        self.enc1 = ConvBlock(self.in_channels, features)
        self.enc2 = ConvBlock(features, features * 2)
        self.bottleneck = ConvBlock(features * 2, features * 4)
        self.dec_recon2 = ConvBlock(features * 4 + features * 2, features * 2)
        self.dec_recon1 = ConvBlock(features * 2 + features, features)
        self.dec_detail2 = ConvBlock(features * 4 + features * 2, features * 2)
        self.dec_detail1 = ConvBlock(features * 2 + features, features)
        self.recon_head = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.detail_head = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        e1 = self.enc1(base)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))

        r2 = self.dec_recon2(torch.cat((self._up(b, e2), e2), dim=1))
        r1 = self.dec_recon1(torch.cat((self._up(r2, e1), e1), dim=1))
        d2 = self.dec_detail2(torch.cat((self._up(b, e2), e2), dim=1))
        d1 = self.dec_detail1(torch.cat((self._up(d2, e1), e1), dim=1))
        return _nhwc_output(self.skip(base) + self.recon_head(r1) + 0.1 * self.detail_head(d1))


class WindowTransformerBlock(nn.Module):
    def __init__(self, channels: int, window_size: int = 8, num_heads: int = 4, shift: bool = False):
        super().__init__()
        if channels % num_heads:
            raise ValueError(f"SwinIR feature channels {channels} must divide num_heads {num_heads}")
        self.window_size = int(window_size)
        self.shift_size = self.window_size // 2 if shift else 0
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        hidden = channels * 4
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def _partition(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        windows = x.view(b, c, h // ws, ws, w // ws, ws)
        return windows.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, ws * ws, c)

    def _reverse(self, windows, b, h, w):
        ws = self.window_size
        x = windows.view(b, h // ws, w // ws, ws, ws, -1)
        return x.permute(0, 5, 1, 3, 2, 4).contiguous().view(b, -1, h, w)

    def forward(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        hp, wp = padded.shape[-2:]
        if self.shift_size:
            padded = torch.roll(padded, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))
        windows = self._partition(padded)
        normalized = self.norm1(windows)
        attended = self.attn(normalized, normalized, normalized, need_weights=False)[0]
        windows = windows + attended
        windows = windows + self.mlp(self.norm2(windows))
        merged = self._reverse(windows, b, hp, wp)
        if self.shift_size:
            merged = torch.roll(merged, shifts=(self.shift_size, self.shift_size), dims=(2, 3))
        return merged[:, :, :h, :w]


class SwinIR(nn.Module):
    """Compact SwinIR-style shifted-window Transformer SR baseline."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", args.get("embed_dim", 32)))
        depth = int(args.get("depth", args.get("num_blocks", 4)))
        window_size = int(args.get("window_size", 8))
        num_heads = int(args.get("num_heads", 4))
        self.shallow = nn.Conv2d(self.in_channels, features, 3, padding=1)
        self.body = nn.ModuleList(
            [WindowTransformerBlock(features, window_size, num_heads, shift=bool(i % 2)) for i in range(depth)]
        )
        self.tail = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        features = self.shallow(base)
        trunk = features
        for block in self.body:
            trunk = block(trunk)
        return _nhwc_output(self.skip(base) + self.tail(trunk))


class HybridAttentionBlock(nn.Module):
    """Compact HAT-style hybrid window and channel attention block.

    HAT (CVPR 2023) combines local window attention with channel attention.
    This task-adapted block keeps the same idea while sharing the lightweight
    window implementation used by the existing SwinIR baseline.
    """

    def __init__(self, channels: int, window_size: int = 8, num_heads: int = 4,
                 shift: bool = False, reduction: int = 16):
        super().__init__()
        self.window = WindowTransformerBlock(channels, window_size, num_heads, shift)
        self.channel = ChannelAttention(channels, reduction)
        self.fuse = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return x + 0.1 * self.fuse(self.channel(self.window(x) - x))


class HAT(nn.Module):
    """Hybrid Attention Transformer-style image SR baseline (CVPR 2023)."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", args.get("embed_dim", 48)))
        depth = int(args.get("depth", args.get("num_blocks", 6)))
        window_size = int(args.get("window_size", 8))
        num_heads = int(args.get("num_heads", 4))
        reduction = int(args.get("reduction", 16))
        self.head = nn.Conv2d(self.in_channels, features, 3, padding=1)
        self.body = nn.ModuleList([
            HybridAttentionBlock(features, window_size, num_heads,
                                 shift=bool(i % 2), reduction=reduction)
            for i in range(depth)
        ])
        self.body_tail = nn.Conv2d(features, features, 3, padding=1)
        self.tail = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(x, scale_factor=self.scale_factor,
                             mode="bilinear", align_corners=False)
        shallow = self.head(base)
        trunk = shallow
        for block in self.body:
            trunk = block(trunk)
        trunk = shallow + self.body_tail(trunk)
        return _nhwc_output(self.skip(base) + self.tail(trunk))


class ResidualDenseTransformerBlock(nn.Module):
    """DRCT-style residual-dense convolution followed by token mixing."""

    def __init__(self, channels: int, growth_channels: int = 24,
                 window_size: int = 8, num_heads: int = 4, shift: bool = False):
        super().__init__()
        growth = max(1, min(int(growth_channels), channels))
        self.conv1 = nn.Conv2d(channels, growth, 3, padding=1)
        self.conv2 = nn.Conv2d(channels + growth, growth, 3, padding=1)
        self.conv3 = nn.Conv2d(channels + 2 * growth, growth, 3, padding=1)
        self.project = nn.Conv2d(channels + 3 * growth, channels, 1)
        self.token_mixer = WindowTransformerBlock(channels, window_size,
                                                  num_heads, shift)

    def forward(self, x):
        a = F.gelu(self.conv1(x))
        b = F.gelu(self.conv2(torch.cat((x, a), dim=1)))
        c = F.gelu(self.conv3(torch.cat((x, a, b), dim=1)))
        dense = self.project(torch.cat((x, a, b, c), dim=1))
        mixed = self.token_mixer(x + 0.1 * dense)
        return x + 0.1 * (mixed - x)


class DRCT(nn.Module):
    """Densely connected residual convolutional Transformer-style SR model."""

    def __init__(self, args=None):
        super().__init__()
        args = args or {}
        self.in_channels = int(args.get("in_channels", 3))
        self.out_channels = int(args.get("out_channels", 3))
        self.scale_factor = int(args.get("scale_factor", 4))
        features = int(args.get("features", args.get("embed_dim", 48)))
        depth = int(args.get("depth", args.get("num_blocks", 8)))
        growth = int(args.get("growth_channels", max(features // 2, 1)))
        window_size = int(args.get("window_size", 8))
        num_heads = int(args.get("num_heads", 4))
        self.head = nn.Conv2d(self.in_channels, features, 3, padding=1)
        self.body = nn.ModuleList([
            ResidualDenseTransformerBlock(features, growth, window_size,
                                           num_heads, shift=bool(i % 2))
            for i in range(depth)
        ])
        self.body_tail = nn.Conv2d(features, features, 3, padding=1)
        self.tail = nn.Conv2d(features, self.out_channels, 3, padding=1)
        self.skip = _skip_projection(self.in_channels, self.out_channels)

    def forward(self, x):
        x = _nchw_input(x, self.in_channels)
        base = F.interpolate(x, scale_factor=self.scale_factor,
                             mode="bilinear", align_corners=False)
        shallow = self.head(base)
        trunk = shallow
        for block in self.body:
            trunk = block(trunk)
        trunk = shallow + self.body_tail(trunk)
        return _nhwc_output(self.skip(base) + self.tail(trunk))


__all__ = ["EDSR", "RCAN", "MWCNN", "D2UNet", "SwinIR", "HAT", "DRCT"]
