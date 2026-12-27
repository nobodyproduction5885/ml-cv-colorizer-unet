"""Stable prepared-manifest-ordered experiment evaluation and failure selection."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal, cast

import torch
from PIL import Image
from torch import Tensor

from image_colorizer.configuration import AppConfig
from image_colorizer.data_preparation.legacy_v3 import read_legacy_split_manifest
from image_colorizer.data_preparation.schemas import ManifestEntry, SplitManifest
from image_colorizer.metrics import (
    MeanColorBaseline,
    grayscale_replication,
    psnr,
    ssim,
)
from image_colorizer.preprocessing import preprocess_target, rgb_tensor_to_image
from image_colorizer.training import build_model, load_checkpoint

from .schemas import (
    AggregateMetrics,
    FailureSelection,
    MetricTriple,
    SampleMetricRecord,
    SampleMetricsDocument,
)

PanelRow = tuple[Image.Image, Image.Image, Image.Image, Image.Image, Image.Image]


def _read_split(
    prepared_root: Path,
    split: str,
    *,
    manifest_schema_version: int,
) -> list[ManifestEntry]:
    path = prepared_root / "manifests" / f"{split}.json"
    try:
        if manifest_schema_version == 3:
            legacy_manifest = read_legacy_split_manifest(
                prepared_root,
                cast(Literal["train", "validation", "test"], split),
            )
            observed_split = legacy_manifest.split
            entries = legacy_manifest.entries
        elif manifest_schema_version == 4:
            current_manifest = SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
            observed_split = current_manifest.split
            entries = current_manifest.entries
        else:
            raise ValueError(
                f"Unsupported prepared manifest schema version: {manifest_schema_version}"
            )
    except Exception as exc:
        raise ValueError(f"Unable to read prepared {split} manifest: {exc}") from exc
    if observed_split != split:
        raise ValueError(f"Prepared split manifest is not for {split!r}.")
    if entries != sorted(entries, key=lambda item: item.source_id):
        raise ValueError(f"Prepared {split} entries are not in canonical source-ID order.")
    if not entries:
        raise ValueError(f"Prepared {split} split must be non-empty.")
    return entries


def _target_tensors(
    prepared_root: Path,
    entries: list[ManifestEntry],
    config: AppConfig,
) -> Iterator[Tensor]:
    for entry in entries:
        path = prepared_root / entry.rgb_output_path
        with Image.open(path) as opened:
            _, target = preprocess_target(
                opened.convert("RGB"),
                height=config.training.img_height,
                width=config.training.img_width,
                resize_policy=config.preprocessing.resize_policy,
            )
        yield target.unsqueeze(0)


def fit_training_mean_color(
    prepared_root: Path,
    config: AppConfig,
    *,
    manifest_schema_version: int = 4,
) -> MeanColorBaseline:
    """Fit the baseline by streaming authoritative training targets."""

    train_entries = _read_split(
        prepared_root,
        "train",
        manifest_schema_version=manifest_schema_version,
    )
    return MeanColorBaseline().fit_batches(_target_tensors(prepared_root, train_entries, config))


def _metrics(prediction: Tensor, target: Tensor, config: AppConfig) -> MetricTriple:
    prediction = prediction.detach().clamp(0.0, 1.0)
    target = target.detach()
    loss = (
        config.loss.l1_weight * (prediction - target).abs().mean()
        + config.loss.mse_weight * (prediction - target).square().mean()
    )
    psnr_value = cast(
        Tensor,
        psnr(
            prediction,
            target,
            data_range=config.metrics.psnr.max_pixel,
            eps=config.metrics.psnr.eps,
            reduction="none",
        ),
    )
    ssim_value = cast(
        Tensor,
        ssim(
            prediction,
            target,
            data_range=config.metrics.ssim.data_range,
            window_size=config.metrics.ssim.window_size,
            sigma=config.metrics.ssim.sigma,
            reduction="none",
        ),
    )
    return MetricTriple(
        loss=float(loss.cpu().item()),
        psnr=float(psnr_value[0].cpu().item()),
        ssim=float(ssim_value[0].cpu().item()),
    )


def aggregate_sample_metrics(samples: list[SampleMetricRecord]) -> AggregateMetrics:
    """Recompute unweighted per-sample means for all prediction families."""

    if not samples:
        raise ValueError("Cannot aggregate an empty sample collection.")

    def average(family: str) -> MetricTriple:
        values = [getattr(sample, family) for sample in samples]
        count = float(len(values))
        return MetricTriple(
            loss=sum(item.loss for item in values) / count,
            psnr=sum(item.psnr for item in values) / count,
            ssim=sum(item.ssim for item in values) / count,
        )

    return AggregateMetrics(
        sample_count=len(samples),
        model=average("model"),
        grayscale_replication=average("grayscale_replication"),
        mean_color=average("mean_color"),
    )


def evaluate_prepared_test(
    *,
    prepared_root: Path,
    config: AppConfig,
    best_checkpoint: Path,
    device: torch.device,
    metric_implementations: dict[str, str],
    manifest_schema_version: int = 4,
) -> tuple[
    SampleMetricsDocument,
    AggregateMetrics,
    MeanColorBaseline,
    dict[str, PanelRow],
]:
    """Evaluate test entries in canonical source-ID order and retain grid panels."""

    baseline = fit_training_mean_color(
        prepared_root,
        config,
        manifest_schema_version=manifest_schema_version,
    )
    model = build_model(config).to(device)
    load_checkpoint(
        model,
        best_checkpoint,
        device,
        config=config,
    )
    model.eval()
    test_entries = _read_split(
        prepared_root,
        "test",
        manifest_schema_version=manifest_schema_version,
    )
    records: list[SampleMetricRecord] = []
    panels: dict[str, PanelRow] = {}
    with torch.no_grad():
        for entry in test_entries:
            target_path = prepared_root / entry.rgb_output_path
            with Image.open(target_path) as opened:
                grayscale, target = preprocess_target(
                    opened.convert("RGB"),
                    height=config.training.img_height,
                    width=config.training.img_width,
                    resize_policy=config.preprocessing.resize_policy,
                )
            grayscale_batch = grayscale.unsqueeze(0).to(device)
            target_batch = target.unsqueeze(0).to(device)
            model_prediction = model(grayscale_batch).clamp(0.0, 1.0)
            grayscale_prediction = grayscale_replication(grayscale_batch)
            mean_prediction = baseline.predict(grayscale_batch)
            model_metrics = _metrics(model_prediction, target_batch, config)
            grayscale_metrics = _metrics(
                grayscale_prediction,
                target_batch,
                config,
            )
            mean_metrics = _metrics(mean_prediction, target_batch, config)
            record = SampleMetricRecord(
                source_id=entry.source_id,
                target_prepared_path=entry.rgb_output_path,
                grayscale_prepared_path=entry.grayscale_output_path,
                width=entry.width,
                height=entry.height,
                model=model_metrics,
                grayscale_replication=grayscale_metrics,
                mean_color=mean_metrics,
                rank_model_psnr=model_metrics.psnr,
                rank_model_ssim=model_metrics.ssim,
                rank_source_id=entry.source_id,
            )
            records.append(record)
            grayscale_rgb = grayscale_replication(grayscale_batch)
            panels[entry.source_id] = (
                rgb_tensor_to_image(grayscale_rgb[0]),
                rgb_tensor_to_image(target_batch[0]),
                rgb_tensor_to_image(grayscale_prediction[0]),
                rgb_tensor_to_image(mean_prediction[0]),
                rgb_tensor_to_image(model_prediction[0]),
            )
    document = SampleMetricsDocument(
        metric_implementations=metric_implementations,
        samples=records,
    )
    return document, aggregate_sample_metrics(records), baseline, panels


def select_failures(
    samples: list[SampleMetricRecord],
    failure_count: int,
) -> FailureSelection:
    """Select lowest model PSNR, then SSIM, then source ID."""

    if failure_count < 1:
        raise ValueError("failure_count must be at least 1.")
    ordered = sorted(
        samples,
        key=lambda item: (
            item.model.psnr,
            item.model.ssim,
            item.source_id,
        ),
    )
    return FailureSelection(
        algorithm_version="lowest-model-psnr-v1",
        requested_count=failure_count,
        selected_source_ids=[
            item.source_id for item in ordered[: min(failure_count, len(ordered))]
        ],
    )


__all__ = [
    "PanelRow",
    "aggregate_sample_metrics",
    "evaluate_prepared_test",
    "fit_training_mean_color",
    "select_failures",
]
