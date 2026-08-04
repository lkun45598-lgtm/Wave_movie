"""EDM denoising UNet for super-resolution with strong multi-scale LR conditioning.

True conditional EDM (no mean head): the network denoises a noisy HR field given a
continuous noise level sigma and the LR field. To prevent conditioning collapse
(the network ignoring LR and only extracting the residual signal from the noisy
input), the upsampled LR is encoded into a feature pyramid and injected at EVERY
encoder scale and the bottleneck. This forces the denoiser to use LR at all noise
levels, so sampling from pure noise is guided by LR toward E[y|lr].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import OrderedDict


class FourierEmbedding(nn.Module):
    """Sinusoidal positional encoding for continuous noise levels."""

    def __init__(self, embed_dim: int = 256, max_period: float = 10000.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_period = max_period

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        half_dim = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half_dim, device=sigma.device) / half_dim
        )
        args = sigma[:, None] * freqs[None, :]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _block(in_channels, features, name):
    """UNet block: Conv-BN-SiLU-Conv-BN-SiLU (SiLU for smoother diffusion grads)."""
    return nn.Sequential(
        OrderedDict([
            (name + "conv1", nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm1", nn.GroupNorm(min(8, features), features)),
            (name + "act1", nn.SiLU()),
            (name + "conv2", nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm2", nn.GroupNorm(min(8, features), features)),
            (name + "act2", nn.SiLU()),
        ])
    )


class EDMUNet(nn.Module):
    """3-scale conditional denoising UNet with multi-scale LR injection.

    Args (via config dict `args`):
        in_channels: noisy HR channels (default 3)
        out_channels: output channels (default 3)
        lr_channels: LR condition channels (default 3)
        init_features: base feature width (default 32 recommended for conditioning)
        scale_factor: SR factor (default 4)
        sigma_embed_dim: Fourier embed width (default 256)
    """

    def __init__(
        self,
        args: dict = None,
        in_channels: int = 3,
        out_channels: int = 3,
        lr_channels: int = 3,
        init_features: int = 32,
        scale_factor: int = 4,
        sigma_embed_dim: int = 256,
    ):
        super().__init__()
        if args is not None:
            in_channels = args.get('in_channels', in_channels)
            out_channels = args.get('out_channels', out_channels)
            lr_channels = args.get('lr_channels', lr_channels)
            init_features = args.get('init_features', init_features)
            scale_factor = args.get('scale_factor', scale_factor)
            sigma_embed_dim = args.get('sigma_embed_dim', sigma_embed_dim)

        f = init_features
        self.scale_factor = scale_factor
        self.lr_channels = lr_channels

        # --- noise-level embedding (projected to each scale) ---
        self.sigma_embed = FourierEmbedding(sigma_embed_dim)
        self.sigma_to_f1 = nn.Linear(sigma_embed_dim, f)
        self.sigma_to_f2 = nn.Linear(sigma_embed_dim, f * 2)
        self.sigma_to_f3 = nn.Linear(sigma_embed_dim, f * 4)
        self.sigma_to_fb = nn.Linear(sigma_embed_dim, f * 8)

        # --- LR feature pyramid (upsample to HR, encode, then pool to each scale) ---
        self.lr_upsample = nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=False)
        self.lr_stem = nn.Sequential(
            nn.Conv2d(lr_channels, f, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(f, f, kernel_size=3, padding=1),
        )

        # --- noisy input stem ---
        self.noisy_stem = nn.Conv2d(in_channels, f, kernel_size=3, padding=1)

        # --- encoder: each level concatenates its LR pyramid feature (f channels) ---
        self.encoder1 = _block(f + f, f, name="enc1")           # noisy(f) + lr(f)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.encoder2 = _block(f + f, f * 2, name="enc2")       # enc1(f) + lr@/2(f)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.encoder3 = _block(f * 2 + f, f * 4, name="enc3")   # enc2(2f) + lr@/4(f)
        self.pool3 = nn.MaxPool2d(2, 2)

        # --- bottleneck: + LR@/8 ---
        self.bottleneck = _block(f * 4 + f, f * 8, name="bottleneck")

        # --- decoder ---
        self.upconv3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.decoder3 = _block(f * 4 * 2, f * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.decoder2 = _block(f * 2 * 2, f * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.decoder1 = _block(f * 2, f, name="dec1")

        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x_noisy, sigma, x_lr=None):
        """Denoise noisy HR (NHWC) given noise level and LR condition (NHWC)."""
        x_noisy = x_noisy.permute(0, 3, 1, 2).contiguous()  # NCHW

        if sigma.ndim > 1:
            sigma = sigma.reshape(-1)
        emb = self.sigma_embed(sigma)  # [B, D]
        s1 = self.sigma_to_f1(emb)[:, :, None, None]
        s2 = self.sigma_to_f2(emb)[:, :, None, None]
        s3 = self.sigma_to_f3(emb)[:, :, None, None]
        sb = self.sigma_to_fb(emb)[:, :, None, None]

        # LR feature pyramid at HR / /2 / /4 / /8 resolutions
        if x_lr is None:
            raise ValueError("EDMUNet is a conditional model and requires x_lr")
        x_lr = x_lr.permute(0, 3, 1, 2).contiguous()
        lr_up = self.lr_upsample(x_lr)
        lr0 = self.lr_stem(lr_up)                       # [B, f, H, W]
        lr1 = F.avg_pool2d(lr0, 2)                       # /2
        lr2 = F.avg_pool2d(lr0, 4)                       # /4
        lr3 = F.avg_pool2d(lr0, 8)                       # /8

        # noisy stem
        h0 = self.noisy_stem(x_noisy)                    # [B, f, H, W]

        # encoder with multi-scale LR injection + per-scale sigma bias
        enc1 = self.encoder1(torch.cat([h0, lr0], dim=1)) + s1
        enc2 = self.encoder2(torch.cat([self.pool1(enc1), self._match_size(lr1, self.pool1(enc1))], dim=1)) + s2
        enc3 = self.encoder3(torch.cat([self.pool2(enc2), self._match_size(lr2, self.pool2(enc2))], dim=1)) + s3

        b_in = self.pool3(enc3)
        bottleneck = self.bottleneck(torch.cat([b_in, self._match_size(lr3, b_in)], dim=1)) + sb

        # decoder
        dec3 = self.upconv3(bottleneck)
        dec3 = self.decoder3(torch.cat([self._match_size(dec3, enc3), enc3], dim=1))
        dec2 = self.upconv2(dec3)
        dec2 = self.decoder2(torch.cat([self._match_size(dec2, enc2), enc2], dim=1))
        dec1 = self.upconv1(dec2)
        dec1 = self.decoder1(torch.cat([self._match_size(dec1, enc1), enc1], dim=1))

        out = self.out_conv(dec1)
        return out.permute(0, 2, 3, 1)  # NHWC

    @staticmethod
    def _match_size(x, ref):
        """Crop/pad x (NCHW) to match ref's spatial size (handles odd dims)."""
        _, _, h, w = x.shape
        _, _, rh, rw = ref.shape
        if h == rh and w == rw:
            return x
        pad_h = max(rh - h, 0)
        pad_w = max(rw - w, 0)
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x[:, :, :rh, :rw]
