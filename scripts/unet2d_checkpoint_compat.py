"""Four-level UNet2D architecture used by the July 2026 NZ checkpoint."""

from collections import OrderedDict

import torch
import torch.nn as nn


class UNet2dCheckpointCompat(nn.Module):
    def __init__(self, args):
        super().__init__()
        in_channels = args.get("in_channels", 3)
        out_channels = args.get("out_channels", 1)
        features = args.get("init_features", 32)
        scale_factor = args.get("scale_factor", 2)

        self.up_sample = nn.Upsample(scale_factor=scale_factor, mode="nearest")
        self.encoder1 = self._block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = self._block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = self._block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = self._block(features * 4, features * 8, name="enc4")
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = self._block(features * 8, features * 16, name="bottleneck")
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = self._block(features * 16, features * 8, name="dec4")
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = self._block(features * 8, features * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = self._block(features * 4, features * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = self._block(features * 2, features, name="dec1")
        self.conv = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, values):
        values = values.contiguous().permute(0, 3, 1, 2)
        values = self.up_sample(values)
        encoded1 = self.encoder1(values)
        encoded2 = self.encoder2(self.pool1(encoded1))
        encoded3 = self.encoder3(self.pool2(encoded2))
        encoded4 = self.encoder4(self.pool3(encoded3))
        bottleneck = self.bottleneck(self.pool4(encoded4))
        decoded4 = self.decoder4(torch.cat((self.upconv4(bottleneck), encoded4), dim=1))
        decoded3 = self.decoder3(torch.cat((self.upconv3(decoded4), encoded3), dim=1))
        decoded2 = self.decoder2(torch.cat((self.upconv2(decoded3), encoded2), dim=1))
        decoded1 = self.decoder1(torch.cat((self.upconv1(decoded2), encoded1), dim=1))
        return self.conv(decoded1).permute(0, 2, 3, 1)

    @staticmethod
    def _block(in_channels, features, name):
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
