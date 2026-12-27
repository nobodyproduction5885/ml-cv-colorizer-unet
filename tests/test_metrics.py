"""Known-input tests for baseline evaluation primitives."""

from __future__ import annotations

import pytest
import torch

from image_colorizer.metrics import (
    MeanColorBaseline,
    MetricAccumulator,
    grayscale_replication,
    psnr,
    ssim,
)


def test_grayscale_replication_repeats_channels() -> None:
    grayscale = torch.tensor([[[[0.0, 0.5], [1.0, 0.25]]]])
    prediction = grayscale_replication(grayscale)
    assert prediction.shape == (1, 3, 2, 2)
    torch.testing.assert_close(prediction[:, 0], grayscale[:, 0])
    torch.testing.assert_close(prediction[:, 2], grayscale[:, 0])


def test_mean_color_baseline_fits_training_targets_only() -> None:
    training_targets = torch.tensor(
        [
            [[[0.0]], [[0.5]], [[1.0]]],
            [[[1.0]], [[0.5]], [[0.0]]],
        ]
    )
    baseline = MeanColorBaseline().fit(training_targets)
    prediction = baseline.predict(torch.zeros(3, 1, 2, 2))

    expected = torch.full((3, 3, 2, 2), 0.5)
    torch.testing.assert_close(prediction, expected)


def test_psnr_known_unit_error_is_zero_db() -> None:
    prediction = torch.zeros(2, 3, 4, 4)
    target = torch.ones_like(prediction)
    assert psnr(prediction, target, eps=1e-12) == pytest.approx(0.0, abs=1e-6)


def test_ssim_identity_is_one() -> None:
    image = torch.rand(2, 3, 8, 8)
    assert ssim(image, image, window_size=7) == pytest.approx(1.0, abs=1e-6)


def test_sample_weighted_metric_aggregation() -> None:
    accumulator = MetricAccumulator()
    accumulator.update(
        mean_loss=1.0,
        psnr_values=torch.tensor([2.0]),
        ssim_values=torch.tensor([0.2]),
    )
    accumulator.update(
        mean_loss=3.0,
        psnr_values=torch.tensor([4.0, 6.0, 8.0]),
        ssim_values=torch.tensor([0.4, 0.6, 0.8]),
    )
    loss, psnr_value, ssim_value = accumulator.averages()
    assert loss == pytest.approx(2.5)
    assert psnr_value == pytest.approx(5.0)
    assert ssim_value == pytest.approx(0.5)
