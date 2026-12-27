"""A compact, real-PyTorch UNet for grayscale-to-RGB colorization.

Output contract:

* Target representation: RGB
* Input range: ``[0, 1]``
* Target range: ``[0, 1]``
* Model output range: ``[0, 1]``
* Output activation: sigmoid
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _normalization_groups(channels: int) -> int:
    """Choose the largest small GroupNorm divisor for ``channels``."""

    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Two convolution, GroupNorm, and SiLU stages."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = _normalization_groups(out_channels)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the convolutional block."""

        return cast(Tensor, self.layers(x))


class UpBlock(nn.Module):
    """Upsample, concatenate an encoder skip, and refine features."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.refine = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        """Upsample ``x`` and combine it with ``skip``."""

        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return cast(Tensor, self.refine(torch.cat((skip, x), dim=1)))


class GrayToColorUNet(nn.Module):
    """Three-level UNet mapping ``[N, 1, H, W]`` to RGB ``[N, 3, H, W]``.

    Inputs are padded on the bottom and right to a multiple of eight and cropped
    back to their original spatial dimensions. This makes the padding behavior
    deterministic while retaining exact output dimensions.
    """

    depth_multiple = 8

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 3,
        base_features: int = 16,
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("GrayToColorUNet requires exactly one input channel.")
        if out_channels != 3:
            raise ValueError("GrayToColorUNet requires exactly three RGB output channels.")
        if base_features < 2:
            raise ValueError("base_features must be at least 2.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_features = base_features

        self.encoder1 = ConvBlock(in_channels, base_features)
        self.encoder2 = ConvBlock(base_features, base_features * 2)
        self.encoder3 = ConvBlock(base_features * 2, base_features * 4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock(base_features * 4, base_features * 8)

        self.decoder3 = UpBlock(base_features * 8, base_features * 4, base_features * 4)
        self.decoder2 = UpBlock(base_features * 4, base_features * 2, base_features * 2)
        self.decoder1 = UpBlock(base_features * 2, base_features, base_features)
        self.output_projection = nn.Conv2d(base_features, out_channels, kernel_size=1)
        self.output_activation = nn.Sigmoid()

    @staticmethod
    def _validate_input(x: Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(
                "Expected input with shape [N, 1, H, W]; "
                f"received a {x.ndim}-dimensional tensor."
            )
        if x.shape[1] != 1:
            raise ValueError(
                "Expected input with one grayscale channel; " f"received {x.shape[1]} channels."
            )
        if x.shape[-2] < 1 or x.shape[-1] < 1:
            raise ValueError("Input height and width must both be positive.")
        if not x.is_floating_point():
            raise TypeError("GrayToColorUNet inputs must be floating-point tensors.")

    @classmethod
    def _pad_to_depth(cls, x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        height, width = x.shape[-2:]
        pad_height = (-height) % cls.depth_multiple
        pad_width = (-width) % cls.depth_multiple
        if pad_height == 0 and pad_width == 0:
            return x, (height, width)

        # Replication padding is defined even for one-pixel dimensions.
        padded = F.pad(x, (0, pad_width, 0, pad_height), mode="replicate")
        return padded, (height, width)

    def forward(self, x: Tensor) -> Tensor:
        """Return a bounded RGB tensor with the input's original spatial size."""

        self._validate_input(x)
        x, original_size = self._pad_to_depth(x)

        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        encoded = self.bottleneck(self.pool(skip3))

        decoded = self.decoder3(encoded, skip3)
        decoded = self.decoder2(decoded, skip2)
        decoded = self.decoder1(decoded, skip1)
        output = self.output_activation(self.output_projection(decoded))

        height, width = original_size
        return cast(Tensor, output[..., :height, :width])


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters in ``model``."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__ = ["ConvBlock", "GrayToColorUNet", "UpBlock", "count_trainable_parameters"]
