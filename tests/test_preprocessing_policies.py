from __future__ import annotations

import hashlib

import pytest
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from image_colorizer.preprocessing import ResizePolicy, preprocess_target, resize_rgb


def _pattern(width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height))
    image.putdata(
        [
            (
                (x * 37 + y * 11) % 256,
                (x * 13 + y * 53) % 256,
                (x * 71 + y * 7) % 256,
            )
            for y in range(height)
            for x in range(width)
        ]
    )
    return image


@pytest.mark.parametrize("size", [(3, 11), (13, 5), (7, 7), (1, 1), (9, 14)])
@pytest.mark.parametrize(
    "policy",
    [
        "stretch-bilinear-v1",
        "aspect-fill-center-crop-v1",
        "aspect-fit-pad-v1",
    ],
)
def test_policies_are_deterministic_and_source_target_aligned(
    size: tuple[int, int],
    policy: ResizePolicy,
) -> None:
    source = _pattern(*size)
    first_gray, first_target = preprocess_target(
        source,
        height=9,
        width=7,
        resize_policy=policy,
    )
    second_gray, second_target = preprocess_target(
        source,
        height=9,
        width=7,
        resize_policy=policy,
    )
    assert first_target.shape == (3, 9, 7)
    assert first_gray.shape == (1, 9, 7)
    assert torch.equal(first_target, second_target)
    assert torch.equal(first_gray, second_gray)
    assert torch.equal(first_gray, TF.rgb_to_grayscale(first_target, num_output_channels=1))


def test_legacy_stretch_retains_existing_pixel_semantics() -> None:
    source = _pattern(5, 9)
    expected = TF.resize(
        source.convert("RGB"),
        [8, 12],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    assert resize_rgb(source, 8, 12, policy="stretch-bilinear-v1").tobytes() == expected.tobytes()


def test_fill_center_crop_and_fit_pad_have_stable_reference_pixels() -> None:
    source = _pattern(9, 5)
    fill = resize_rgb(source, 11, 7, policy="aspect-fill-center-crop-v1")
    fit = resize_rgb(source, 11, 7, policy="aspect-fit-pad-v1")
    assert fill.size == fit.size == (7, 11)
    assert hashlib.sha256(fill.tobytes()).hexdigest() == (
        "33a11178a8e13995"  # pragma: allowlist secret
        "263b69117edad3f9"  # pragma: allowlist secret
        "a7013e633a5594c2"  # pragma: allowlist secret
        "827916293a8b36c5"  # pragma: allowlist secret
    )
    assert hashlib.sha256(fit.tobytes()).hexdigest() == (
        "8d1287e6b0a48705"  # pragma: allowlist secret
        "5732fb4a20a0664a"  # pragma: allowlist secret
        "08e8017160a814d4"  # pragma: allowlist secret
        "dfbff5339176727a"  # pragma: allowlist secret
    )
    assert fit.getpixel((0, 0)) == (0, 0, 0)
    assert fit.getpixel((6, 10)) == (0, 0, 0)


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported preprocessing resize policy"):
        resize_rgb(
            _pattern(3, 3),
            4,
            4,
            policy="unknown-v1",  # type: ignore[arg-type]
        )
