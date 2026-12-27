"""Image-domain baselines, metrics, and sample-weighted aggregation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

PSNR_IMPLEMENTATION = "psnr_rgb_data_range_1_v1"
SSIM_IMPLEMENTATION = "ssim_rgb_gaussian_window_v1"
GRAYSCALE_BASELINE_IMPLEMENTATION = "grayscale_replication_rgb_v1"
MEAN_COLOR_BASELINE_IMPLEMENTATION = "mean_color_train_targets_streaming_v1"


def grayscale_replication(grayscale: Tensor) -> Tensor:
    """Repeat a one-channel tensor into a three-channel RGB baseline."""

    if grayscale.ndim != 4 or grayscale.shape[1] != 1:
        raise ValueError("Expected grayscale input with shape [N, 1, H, W].")
    return grayscale.repeat(1, 3, 1, 1)


class MeanColorBaseline:
    """Constant RGB baseline fitted only from training targets."""

    def __init__(self) -> None:
        self.mean_color: Tensor | None = None
        self.pixel_count = 0

    def fit(self, targets: Tensor) -> MeanColorBaseline:
        """Fit a three-channel mean from ``[N, 3, H, W]`` training targets."""

        if targets.ndim != 4 or targets.shape[1] != 3 or targets.shape[0] == 0:
            raise ValueError("Expected non-empty RGB targets with shape [N, 3, H, W].")
        values = targets.to(dtype=torch.float64)
        self.pixel_count = int(values.shape[0] * values.shape[2] * values.shape[3])
        self.mean_color = (values.sum(dim=(0, 2, 3)) / float(self.pixel_count)).to(torch.float32)
        return self

    def fit_batches(self, targets: Iterable[Tensor]) -> MeanColorBaseline:
        """Fit from target batches without concatenating the training collection."""

        channel_sum = torch.zeros(3, dtype=torch.float64)
        pixel_count = 0
        for batch in targets:
            if batch.ndim != 4 or batch.shape[1] != 3 or batch.shape[0] == 0:
                raise ValueError("Expected non-empty RGB target batches with shape [N, 3, H, W].")
            values = batch.detach().to(device="cpu", dtype=torch.float64)
            channel_sum += values.sum(dim=(0, 2, 3))
            pixel_count += int(values.shape[0] * values.shape[2] * values.shape[3])
        if pixel_count == 0:
            raise ValueError("Cannot fit a mean-color baseline from an empty iterator.")
        self.pixel_count = pixel_count
        self.mean_color = (channel_sum / float(pixel_count)).to(torch.float32)
        return self

    def fit_loader(
        self,
        loader: Iterable[tuple[Tensor, Tensor]],
    ) -> MeanColorBaseline:
        """Fit from the target side of a paired training loader."""

        return self.fit_batches(target for _, target in loader)

    def predict(self, grayscale: Tensor) -> Tensor:
        """Return the fitted constant color at the input batch/spatial shape."""

        if self.mean_color is None:
            raise RuntimeError("MeanColorBaseline must be fitted before prediction.")
        if grayscale.ndim != 4 or grayscale.shape[1] != 1:
            raise ValueError("Expected grayscale input with shape [N, 1, H, W].")
        color = self.mean_color.to(device=grayscale.device, dtype=grayscale.dtype)
        return color.view(1, 3, 1, 1).expand(
            grayscale.shape[0],
            3,
            grayscale.shape[2],
            grayscale.shape[3],
        )


def psnr(
    prediction: Tensor,
    target: Tensor,
    *,
    data_range: float = 1.0,
    eps: float = 1e-10,
    reduction: str = "mean",
) -> float | Tensor:
    """Compute RGB PSNR per sample, using the declared ``[0, 1]`` data range."""

    _validate_image_pair(prediction, target)
    mse = (prediction - target).square().mean(dim=(1, 2, 3))
    values = 20.0 * torch.log10(
        torch.as_tensor(data_range, device=mse.device, dtype=mse.dtype) / torch.sqrt(mse + eps)
    )
    if reduction == "none":
        return values.detach()
    if reduction == "mean":
        return float(values.mean().detach().cpu().item())
    raise ValueError("PSNR reduction must be 'mean' or 'none'.")


def ssim(
    prediction: Tensor,
    target: Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    reduction: str = "mean",
) -> float | Tensor:
    """Compute Gaussian-window SSIM using the original luminance/contrast formula.

    The implementation operates independently on each RGB channel using a
    normalized Gaussian window, constants ``K1=0.01`` and ``K2=0.03``, and then
    averages spatially and across channels for each sample.
    """

    _validate_image_pair(prediction, target)
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("SSIM window_size must be a positive odd integer.")
    if sigma <= 0.0:
        raise ValueError("SSIM sigma must be positive.")

    effective_size = min(window_size, prediction.shape[-2], prediction.shape[-1])
    if effective_size % 2 == 0:
        effective_size -= 1
    effective_size = max(effective_size, 1)

    window = _gaussian_window(
        effective_size,
        sigma,
        channels=prediction.shape[1],
        device=prediction.device,
        dtype=prediction.dtype,
    )
    padding = effective_size // 2
    mu_x = F.conv2d(prediction, window, padding=padding, groups=prediction.shape[1])
    mu_y = F.conv2d(target, window, padding=padding, groups=target.shape[1])
    mu_x_sq = mu_x.square()
    mu_y_sq = mu_y.square()
    mu_xy = mu_x * mu_y

    sigma_x_sq = (
        F.conv2d(prediction.square(), window, padding=padding, groups=prediction.shape[1]) - mu_x_sq
    ).clamp_min(0.0)
    sigma_y_sq = (
        F.conv2d(target.square(), window, padding=padding, groups=target.shape[1]) - mu_y_sq
    ).clamp_min(0.0)
    sigma_xy = (
        F.conv2d(prediction * target, window, padding=padding, groups=prediction.shape[1]) - mu_xy
    )

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    values = (numerator / denominator.clamp_min(torch.finfo(prediction.dtype).eps)).mean(
        dim=(1, 2, 3)
    )
    if reduction == "none":
        return values.detach()
    if reduction == "mean":
        return float(values.mean().detach().cpu().item())
    raise ValueError("SSIM reduction must be 'mean' or 'none'.")


@dataclass(slots=True)
class MetricAccumulator:
    """Accumulate loss, PSNR, and SSIM with sample-count weighting."""

    loss_sum: float = 0.0
    psnr_sum: float = 0.0
    ssim_sum: float = 0.0
    sample_count: int = 0

    def update(
        self,
        *,
        mean_loss: float,
        psnr_values: Tensor,
        ssim_values: Tensor,
    ) -> None:
        batch_size = int(psnr_values.numel())
        if batch_size == 0 or ssim_values.numel() != batch_size:
            raise ValueError("Metric updates require matching non-empty per-sample values.")
        self.loss_sum += mean_loss * batch_size
        self.psnr_sum += float(psnr_values.sum().cpu().item())
        self.ssim_sum += float(ssim_values.sum().cpu().item())
        self.sample_count += batch_size

    def averages(self) -> tuple[float, float, float]:
        if self.sample_count == 0:
            raise ValueError("Cannot aggregate metrics from an empty loader.")
        denominator = float(self.sample_count)
        return (
            self.loss_sum / denominator,
            self.psnr_sum / denominator,
            self.ssim_sum / denominator,
        )


def _validate_image_pair(prediction: Tensor, target: Tensor) -> None:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Prediction and target must have matching [N, C, H, W] shapes.")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("Image metrics require floating-point tensors.")


def _gaussian_window(
    size: int,
    sigma: float,
    *,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    coordinates = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    kernel_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.view(1, 1, size, size).expand(channels, 1, size, size).contiguous()


__all__ = [
    "GRAYSCALE_BASELINE_IMPLEMENTATION",
    "MEAN_COLOR_BASELINE_IMPLEMENTATION",
    "PSNR_IMPLEMENTATION",
    "SSIM_IMPLEMENTATION",
    "MeanColorBaseline",
    "MetricAccumulator",
    "grayscale_replication",
    "psnr",
    "ssim",
]
