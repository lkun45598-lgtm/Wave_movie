"""Lightweight UNet2D for super-resolution baseline.

Simplified from the original 4-layer UNet to 3 layers with reduced channel count.
Structure: 3 encoder blocks + bottleneck + 3 decoder blocks with skip connections.
Channel progression: 16 -> 32 -> 64 -> 128 (bottleneck).
"""

import torch
import torch.nn as nn

from collections import OrderedDict


class UNet2d(nn.Module):
    """Lightweight 3-layer U-Net for super-resolution.

    Args in config dict:
        in_channels (int): Input channels, default 3
        out_channels (int): Output channels, default 3
        init_features (int): Initial feature channels, default 16
        scale_factor (int): Upsampling factor before encoder, default 4
    """

    def __init__(self, args):
        super(UNet2d, self).__init__()
        in_channels = args.get('in_channels', 3)
        out_channels = args.get('out_channels', 3)
        init_features = args.get('init_features', 16)
        scale_factor = args.get('scale_factor', 4)

        features = init_features
        self.up_sample = nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=False)

        # 3-layer encoder (downsample to 1/8 resolution)
        self.encoder1 = UNet2d._block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = UNet2d._block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = UNet2d._block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck at 1/8 resolution
        self.bottleneck = UNet2d._block(features * 4, features * 8, name="bottleneck")

        # 3-layer decoder with skip connections
        self.upconv3 = nn.ConvTranspose2d(
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.decoder3 = UNet2d._block((features * 4) * 2, features * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose2d(
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.decoder2 = UNet2d._block((features * 2) * 2, features * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose2d(
            features * 2, features, kernel_size=2, stride=2
        )
        self.decoder1 = UNet2d._block(features * 2, features, name="dec1")

        # Output projection
        self.conv = nn.Conv2d(
            in_channels=features, out_channels=out_channels, kernel_size=1
        )

    def forward(self, x):
        """Forward pass with NHWC -> NCHW conversion and upsampling.

        Args:
            x: Input tensor in NHWC format (batch, height, width, channels)

        Returns:
            Output tensor in NHWC format (batch, height*scale, width*scale, channels)
        """
        x = x.contiguous()
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        x = self.up_sample(x)

        # Encoder path with skip connections
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool3(enc3))

        # Decoder path with skip connections.
        # Align upsampled feature size to the skip tensor (handles odd dims).
        dec3 = self.upconv3(bottleneck)
        dec3 = self._match_size(dec3, enc3)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = self._match_size(dec2, enc2)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = self._match_size(dec1, enc1)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        out = self.conv(dec1)

        return out.permute(0, 2, 3, 1)  # NCHW -> NHWC

    @staticmethod
    def _match_size(x, ref):
        """Center-crop or pad x (NCHW) to match ref's spatial size.

        Handles odd input dimensions where pooling then upsampling produces a
        size mismatch (e.g. 37 -> pool -> 18 -> upsample -> 36 != 37).
        """
        _, _, h, w = x.shape
        _, _, rh, rw = ref.shape
        if h == rh and w == rw:
            return x
        # Pad if smaller
        pad_h = max(rh - h, 0)
        pad_w = max(rw - w, 0)
        if pad_h > 0 or pad_w > 0:
            x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h))
        # Crop if larger
        return x[:, :, :rh, :rw]

    @staticmethod
    def _block(in_channels, features, name):
        """Standard U-Net block: Conv-BN-Tanh-Conv-BN-Tanh."""
        return nn.Sequential(
            OrderedDict(
                [
                    (
                        name + "conv1",
                        nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm1", nn.BatchNorm2d(num_features=features)),
                    (name + "tanh1", nn.Tanh()),
                    (
                        name + "conv2",
                        nn.Conv2d(
                            in_channels=features,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm2", nn.BatchNorm2d(num_features=features)),
                    (name + "tanh2", nn.Tanh()),
                ]
            )
        )
