"""Shared preprocessing for training, evaluation, and inference.

The baseline contract is grayscale ``[0, 1]`` input derived from an RGB
``[0, 1]`` image, with spatial resizing applied before grayscale conversion.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, cast

from PIL import Image
from torch import Tensor
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

SpatialTransform = Callable[[Image.Image], Image.Image]
ResizePolicy = Literal[
    "stretch-bilinear-v1",
    "aspect-fill-center-crop-v1",
    "aspect-fit-pad-v1",
]


def _resize(image: Image.Image, height: int, width: int) -> Image.Image:
    return cast(
        Image.Image,
        TF.resize(
            image,
            [height, width],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        ),
    )


def resize_rgb(
    image: Image.Image,
    height: int,
    width: int,
    *,
    policy: ResizePolicy = "stretch-bilinear-v1",
) -> Image.Image:
    """Convert to RGB using one explicit deterministic spatial policy."""

    if height < 1 or width < 1:
        raise ValueError("Preprocessing height and width must be positive.")
    rgb = image.convert("RGB")
    if policy == "stretch-bilinear-v1":
        return _resize(rgb, height, width)

    source_width, source_height = rgb.size
    if policy == "aspect-fill-center-crop-v1":
        if width * source_height >= height * source_width:
            resized_width = width
            resized_height = math.ceil(source_height * width / source_width)
        else:
            resized_height = height
            resized_width = math.ceil(source_width * height / source_height)
        resized = _resize(rgb, resized_height, resized_width)
        return cast(Image.Image, TF.center_crop(resized, [height, width]))

    if policy == "aspect-fit-pad-v1":
        if width * source_height <= height * source_width:
            resized_width = width
            resized_height = max(1, source_height * width // source_width)
        else:
            resized_height = height
            resized_width = max(1, source_width * height // source_height)
        resized = _resize(rgb, resized_height, resized_width)
        left = (width - resized_width) // 2
        top = (height - resized_height) // 2
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        canvas.paste(resized, (left, top))
        return canvas

    raise ValueError(f"Unsupported preprocessing resize policy: {policy!r}.")


def preprocess_target(
    image: Image.Image,
    *,
    height: int,
    width: int,
    resize_policy: ResizePolicy = "stretch-bilinear-v1",
    spatial_transform: SpatialTransform | None = None,
) -> tuple[Tensor, Tensor]:
    """Return grayscale input and RGB target tensors from the same image.

    Spatial augmentation is applied once to the RGB target. The grayscale input
    is derived afterward, so augmentation cannot break source/target alignment.
    """

    rgb = image.convert("RGB")
    if spatial_transform is not None:
        rgb = spatial_transform(rgb)
    resized = resize_rgb(rgb, height, width, policy=resize_policy)
    target = TF.to_tensor(resized)
    grayscale = TF.rgb_to_grayscale(target, num_output_channels=1)
    return grayscale, target


def preprocess_inference_input(
    image: Image.Image,
    *,
    height: int,
    width: int,
    resize_policy: ResizePolicy = "stretch-bilinear-v1",
) -> Tensor:
    """Apply the same resize and ``[0, 1]`` grayscale scaling used for training."""

    grayscale, _ = preprocess_target(
        image,
        height=height,
        width=width,
        resize_policy=resize_policy,
    )
    return grayscale


def rgb_tensor_to_image(tensor: Tensor) -> Image.Image:
    """Clamp a ``[3, H, W]`` model output safely and return an RGB image."""

    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(
            "Expected an RGB tensor with shape [3, H, W]; " f"received {tuple(tensor.shape)}."
        )
    image = cast(Image.Image, TF.to_pil_image(tensor.detach().cpu().clamp(0.0, 1.0)))
    return image.convert("RGB")


__all__ = [
    "SpatialTransform",
    "preprocess_inference_input",
    "preprocess_target",
    "resize_rgb",
    "rgb_tensor_to_image",
]
