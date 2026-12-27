"""Shared preprocessing and exact grayscale/target relationship tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from dataset import PairedImageDataset
from image_colorizer.preprocessing import (
    preprocess_inference_input,
    preprocess_target,
    rgb_tensor_to_image,
)


def test_dataset_requires_existing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PairedImageDataset(tmp_path / "missing")


def test_dataset_requires_matching_after_image(tmp_path: Path) -> None:
    Image.new("L", (4, 4)).save(tmp_path / "sample_before.png")
    with pytest.raises(FileNotFoundError, match="Missing matching"):
        PairedImageDataset(tmp_path)


def test_dataset_grayscale_is_derived_from_exact_rgb_target(synthetic_data: Path) -> None:
    dataset = PairedImageDataset(synthetic_data / "train", height=8, width=8)
    grayscale, target = dataset[0]

    expected = TF.rgb_to_grayscale(target, num_output_channels=1)
    torch.testing.assert_close(grayscale, expected, rtol=0.0, atol=0.0)
    assert grayscale.shape == (1, 8, 8)
    assert target.shape == (3, 8, 8)
    assert float(grayscale.min()) >= 0.0
    assert float(target.max()) <= 1.0


def test_inference_preprocessing_matches_training_contract(synthetic_data: Path) -> None:
    after_path = sorted((synthetic_data / "test").glob("*_after.png"))[0]
    with Image.open(after_path) as image:
        training_input, _ = preprocess_target(image, height=8, width=8)
    with Image.open(after_path) as image:
        inference_input = preprocess_inference_input(image, height=8, width=8)

    torch.testing.assert_close(training_input, inference_input, rtol=0.0, atol=0.0)


def test_spatial_transform_precedes_grayscale_derivation() -> None:
    image = Image.new("RGB", (4, 4), color=(200, 40, 10))

    def flip(rgb: Image.Image) -> Image.Image:
        return rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    grayscale, target = preprocess_target(
        image,
        height=4,
        width=4,
        spatial_transform=flip,
    )
    torch.testing.assert_close(
        grayscale,
        TF.rgb_to_grayscale(target, num_output_channels=1),
        rtol=0.0,
        atol=0.0,
    )


def test_export_clamps_and_returns_real_rgb_image() -> None:
    tensor = torch.tensor(
        [
            [[-1.0, 0.5], [1.5, 0.25]],
            [[0.1, 0.2], [0.3, 0.4]],
            [[0.9, 0.8], [0.7, 0.6]],
        ]
    )
    image = rgb_tensor_to_image(tensor)
    assert image.mode == "RGB"
    assert image.size == (2, 2)
