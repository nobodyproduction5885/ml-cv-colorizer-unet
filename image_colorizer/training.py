"""Real-PyTorch training, evaluation, accumulation, and checkpoint semantics."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageFilter
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from dataset import PairedImageDataset
from image_colorizer.configuration import AppConfig
from image_colorizer.metrics import (
    PSNR_IMPLEMENTATION,
    SSIM_IMPLEMENTATION,
    MetricAccumulator,
    psnr,
    ssim,
)
from image_colorizer.preprocessing import SpatialTransform
from model_parts.unet import GrayToColorUNet, count_trainable_parameters

LOGGER = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 3
RESUME_CRITICAL_CONFIG_VERSION = 2
PRIMARY_SELECTION_METRIC = "validation_loss"
METRIC_IMPLEMENTATIONS = {
    "loss": "weighted_l1_plus_mse_v1",
    "psnr": PSNR_IMPLEMENTATION,
    "ssim": SSIM_IMPLEMENTATION,
}
INITIAL_OUTPUT_CONTRACT = {
    "target_representation": "RGB",
    "input_range": "[0, 1]",
    "target_range": "[0, 1]",
    "model_output_range": "[0, 1]",
    "output_activation": "sigmoid",
}
ALLOWED_RESUME_CONFIG_DIFFERENCES = (
    "training.epochs, provided it is not below completed_epoch",
    "all artifact and dataset directory paths",
    "model name, architecture label, checkpoint path, and filename",
    "training.pin_memory",
    "runtime.preferred_device",
    "runtime.logging presentation",
)

Batch = tuple[Tensor, Tensor]
BatchLoader = Iterable[Batch]
LoaderTriplet = tuple[DataLoader[Batch], DataLoader[Batch], DataLoader[Batch]]
Scheduler = LRScheduler | ReduceLROnPlateau


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be trusted or resumed."""


@dataclass(slots=True)
class TrainingHistory:
    """Sample-weighted metrics captured for each completed epoch."""

    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    train_psnrs: list[float] = field(default_factory=list)
    val_psnrs: list[float] = field(default_factory=list)
    train_ssims: list[float] = field(default_factory=list)
    val_ssims: list[float] = field(default_factory=list)


@dataclass(slots=True)
class EpochResult:
    """Metrics and optimizer-step count from one epoch."""

    loss: float
    psnr: float
    ssim: float
    sample_count: int
    optimizer_steps: int = 0


@dataclass(slots=True)
class TrainingSummary:
    """Structured output describing a complete or resumed training run."""

    history: TrainingHistory
    best_checkpoint: Path
    last_checkpoint: Path
    best_val_loss: float
    best_val_psnr: float
    best_metric_epoch: int
    epochs_completed: int
    global_optimizer_step: int
    test_loss: float
    test_psnr: float
    test_ssim: float
    test_sample_count: int
    metrics_plot: Path | None = None


@dataclass(slots=True)
class EvaluationResult:
    """Sample-weighted image metrics from evaluation."""

    loss: float
    psnr: float
    ssim: float
    sample_count: int


@dataclass(slots=True)
class _RuntimeStateSnapshot:
    """Deep, non-aliasing snapshots used to roll back a failed live restore."""

    model_state: dict[str, Any]
    optimizer_state: dict[str, Any] | None
    scheduler_state: dict[str, Any] | None
    scaler_state: dict[str, Any] | None
    loader_generator_state: Tensor | None
    torch_rng_state: Tensor | None
    cuda_rng_state_all: list[Tensor] | None


def build_model(config: AppConfig) -> GrayToColorUNet:
    """Instantiate the shipped model from typed configuration."""

    return GrayToColorUNet(
        in_channels=config.model.in_channels,
        out_channels=config.model.out_channels,
        base_features=config.model.base_features,
    )


def build_spatial_transform(augmentations: Sequence[str]) -> SpatialTransform | None:
    """Build RGB-only spatial augmentation applied before grayscale derivation."""

    if not augmentations:
        return None

    def apply(image: Image.Image) -> Image.Image:
        current = image
        for name in augmentations:
            if name == "horizontal_flip" and torch.rand(()).item() < 0.5:
                current = TF.hflip(current)
            elif name == "vertical_flip" and torch.rand(()).item() < 0.5:
                current = TF.vflip(current)
            elif name == "random_rotation":
                angle = float(torch.empty(()).uniform_(-15.0, 15.0).item())
                current = TF.rotate(
                    current,
                    angle,
                    interpolation=InterpolationMode.BILINEAR,
                )
            elif name == "gaussian_blur":
                radius = float(torch.empty(()).uniform_(0.0, 1.5).item())
                current = current.filter(ImageFilter.GaussianBlur(radius=radius))
        return current

    return apply


def get_dataloaders(config: AppConfig) -> LoaderTriplet:
    """Construct loaders using the shared RGB-to-grayscale preprocessing contract."""

    training = config.training
    data = config.directories.data
    train_dataset = PairedImageDataset(
        data.train,
        height=training.img_height,
        width=training.img_width,
        resize_policy=config.preprocessing.resize_policy,
        spatial_transform=build_spatial_transform(training.augmentations),
    )
    val_dataset = PairedImageDataset(
        data.val,
        height=training.img_height,
        width=training.img_width,
        resize_policy=config.preprocessing.resize_policy,
    )
    test_dataset = PairedImageDataset(
        data.test,
        height=training.img_height,
        width=training.img_width,
        resize_policy=config.preprocessing.resize_policy,
    )
    kwargs: dict[str, Any] = {
        "batch_size": training.batch_size,
        "pin_memory": training.pin_memory,
        "num_workers": training.num_workers,
    }
    generator = torch.Generator()
    if config.runtime.seed is not None:
        generator.manual_seed(config.runtime.seed)
    return (
        DataLoader(
            train_dataset,
            shuffle=training.shuffle,
            generator=generator,
            **kwargs,
        ),
        DataLoader(val_dataset, shuffle=False, **kwargs),
        DataLoader(test_dataset, shuffle=False, **kwargs),
    )


def setup_optimizer_scheduler(model: nn.Module, config: AppConfig) -> tuple[Optimizer, Scheduler]:
    """Create the configured optimizer and learning-rate scheduler."""

    optimizer_params = config.optimizer.params.model_dump()
    if config.optimizer.type == "adam":
        optimizer: Optimizer = torch.optim.Adam(model.parameters(), **optimizer_params)
    else:
        optimizer = torch.optim.SGD(model.parameters(), **optimizer_params)

    scheduler_params = config.scheduler.params.model_dump()
    if config.scheduler.type == "ReduceLROnPlateau":
        if config.scheduler.params.mode != "min":
            raise ValueError(
                "ReduceLROnPlateau must use mode='min' because validation loss "
                "is the primary checkpoint-selection metric."
            )
        scheduler: Scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            **scheduler_params,
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **scheduler_params)
    return optimizer, scheduler


def _loss(
    prediction: Tensor,
    target: Tensor,
    *,
    l1_criterion: nn.Module,
    mse_criterion: nn.Module,
    l1_weight: float,
    mse_weight: float,
) -> Tensor:
    return cast(
        Tensor,
        l1_weight * l1_criterion(prediction, target)
        + mse_weight * mse_criterion(prediction, target),
    )


def _autocast_context(device: torch.device, dtype: torch.dtype | None) -> Any:
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _metric_values(
    prediction: Tensor,
    target: Tensor,
    config: AppConfig,
) -> tuple[Tensor, Tensor]:
    prediction = prediction.detach().clamp(0.0, 1.0)
    psnr_values = cast(
        Tensor,
        psnr(
            prediction,
            target,
            data_range=config.metrics.psnr.max_pixel,
            eps=config.metrics.psnr.eps,
            reduction="none",
        ),
    )
    ssim_values = cast(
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
    return psnr_values, ssim_values


def _normalize_accumulated_gradients(
    model: nn.Module,
    *,
    samples_in_group: int,
) -> None:
    if samples_in_group <= 0:
        raise ValueError("An accumulation group must contain at least one sample.")
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(samples_in_group)


def _step_optimizer(
    model: nn.Module,
    optimizer: Optimizer,
    *,
    scaler: torch.amp.GradScaler | None,
    samples_in_group: int,
) -> None:
    if scaler is not None:
        scaler.unscale_(optimizer)
    _normalize_accumulated_gradients(
        model,
        samples_in_group=samples_in_group,
    )
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch(
    model: nn.Module,
    device: torch.device,
    train_loader: BatchLoader,
    optimizer: Optimizer,
    config: AppConfig,
    *,
    scaler: torch.amp.GradScaler | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> EpochResult:
    """Train one epoch with sample-weighted gradient accumulation.

    Each mean microbatch loss is multiplied by its sample count before
    backpropagation. Gradients are divided by the actual number of samples in
    the complete or final partial group immediately before the optimizer step.
    """

    model.train()
    optimizer.zero_grad(set_to_none=True)
    l1_criterion = nn.L1Loss()
    mse_criterion = nn.MSELoss()
    accumulator = MetricAccumulator()
    batches_in_group = 0
    samples_in_group = 0
    optimizer_steps = 0

    for grayscale, target in train_loader:
        batch_size = int(grayscale.shape[0])
        if batch_size <= 0:
            raise ValueError("Training microbatches must contain at least one sample.")
        grayscale = grayscale.to(device)
        target = target.to(device)
        with _autocast_context(device, autocast_dtype):
            prediction = model(grayscale)
            loss = _loss(
                prediction,
                target,
                l1_criterion=l1_criterion,
                mse_criterion=mse_criterion,
                l1_weight=config.loss.l1_weight,
                mse_weight=config.loss.mse_weight,
            )
            summed_sample_loss = loss * batch_size

        if scaler is not None:
            scaler.scale(summed_sample_loss).backward()
        else:
            summed_sample_loss.backward()
        batches_in_group += 1
        samples_in_group += batch_size

        psnr_values, ssim_values = _metric_values(prediction, target, config)
        accumulator.update(
            mean_loss=float(loss.detach().cpu().item()),
            psnr_values=psnr_values,
            ssim_values=ssim_values,
        )

        if batches_in_group == config.training.accumulation_steps:
            _step_optimizer(
                model,
                optimizer,
                scaler=scaler,
                samples_in_group=samples_in_group,
            )
            batches_in_group = 0
            samples_in_group = 0
            optimizer_steps += 1

    if batches_in_group:
        _step_optimizer(
            model,
            optimizer,
            scaler=scaler,
            samples_in_group=samples_in_group,
        )
        optimizer_steps += 1

    loss_value, psnr_value, ssim_value = accumulator.averages()
    return EpochResult(
        loss=loss_value,
        psnr=psnr_value,
        ssim=ssim_value,
        sample_count=accumulator.sample_count,
        optimizer_steps=optimizer_steps,
    )


def evaluate_loader(
    model: nn.Module,
    device: torch.device,
    loader: BatchLoader,
    config: AppConfig,
    *,
    autocast_dtype: torch.dtype | None = None,
) -> EpochResult:
    """Evaluate a non-empty loader with sample-count weighting."""

    model.eval()
    l1_criterion = nn.L1Loss()
    mse_criterion = nn.MSELoss()
    accumulator = MetricAccumulator()
    with torch.no_grad():
        for grayscale, target in loader:
            grayscale = grayscale.to(device)
            target = target.to(device)
            with _autocast_context(device, autocast_dtype):
                prediction = model(grayscale)
                loss = _loss(
                    prediction,
                    target,
                    l1_criterion=l1_criterion,
                    mse_criterion=mse_criterion,
                    l1_weight=config.loss.l1_weight,
                    mse_weight=config.loss.mse_weight,
                )
            psnr_values, ssim_values = _metric_values(prediction, target, config)
            accumulator.update(
                mean_loss=float(loss.detach().cpu().item()),
                psnr_values=psnr_values,
                ssim_values=ssim_values,
            )

    loss_value, psnr_value, ssim_value = accumulator.averages()
    return EpochResult(
        loss=loss_value,
        psnr=psnr_value,
        ssim=ssim_value,
        sample_count=accumulator.sample_count,
    )


def _checkpoint_paths(config: AppConfig) -> tuple[Path, Path]:
    best = config.model.path / config.model.file_name
    last = best.with_name(f"{best.stem}.last{best.suffix}")
    return best, last


def _code_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def _resume_critical_config(
    config: AppConfig, *, schema_version: int = RESUME_CRITICAL_CONFIG_VERSION
) -> dict[str, Any]:
    """Return the canonical, versioned configuration required for continuation.

    Deliberately excluded fields are listed in
    ``ALLOWED_RESUME_CONFIG_DIFFERENCES``. Mapping equality, rather than JSON
    key order, defines canonical equivalence.
    """

    if schema_version not in {1, RESUME_CRITICAL_CONFIG_VERSION}:
        raise CheckpointError(
            f"Unsupported resume-critical configuration schema version {schema_version!r}; "
            f"supported versions are 1 and {RESUME_CRITICAL_CONFIG_VERSION}."
        )
    result: dict[str, Any] = {
        "schema_version": schema_version,
        "model": {
            "in_channels": config.model.in_channels,
            "out_channels": config.model.out_channels,
            "base_features": config.model.base_features,
        },
        "output_contract": config.output_contract.model_dump(mode="json"),
        "preprocessing": config.preprocessing.model_dump(mode="json"),
        "loss": config.loss.model_dump(mode="json"),
        "optimizer": config.optimizer.model_dump(mode="json"),
        "scheduler": config.scheduler.model_dump(mode="json"),
        "training": {
            "batch_size": config.training.batch_size,
            "accumulation_steps": config.training.accumulation_steps,
            "shuffle": config.training.shuffle,
            "augmentations": list(config.training.augmentations),
            "img_height": config.training.img_height,
            "img_width": config.training.img_width,
            "num_workers": config.training.num_workers,
            "mixed_precision": config.training.mixed_precision,
            "early_stopping": config.training.early_stopping,
            "early_stopping_patience": config.training.early_stopping_patience,
            "step_decrease_interval": config.training.step_decrease_interval,
        },
        "runtime": {
            "seed": config.runtime.seed,
            "deterministic_algorithms": config.runtime.deterministic_algorithms,
            "cudnn_benchmark": config.runtime.cudnn_benchmark,
        },
        "metrics": {
            "config": config.metrics.model_dump(mode="json"),
            "implementations": METRIC_IMPLEMENTATIONS.copy(),
            "primary_selection_metric": PRIMARY_SELECTION_METRIC,
        },
        "dataset": {
            "identifier": config.dataset.identifier,
            "split_identifier": config.dataset.split_identifier,
        },
    }
    if schema_version == 1:
        del result["preprocessing"]
    return result


def _stored_resume_schema_version(stored: Mapping[str, Any]) -> int:
    version = stored.get("schema_version")
    if not _is_int(version) or version not in {1, RESUME_CRITICAL_CONFIG_VERSION}:
        raise CheckpointError(
            "Unsupported resume-critical configuration schema version "
            f"{version!r}; supported versions are 1 and "
            f"{RESUME_CRITICAL_CONFIG_VERSION}."
        )
    return cast(int, version)


def _normalized_resume_critical_config(stored: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize frozen v1 semantics to v2 solely for compatibility comparison."""

    version = _stored_resume_schema_version(stored)
    normalized = deepcopy(dict(stored))
    if version == 1:
        normalized["schema_version"] = RESUME_CRITICAL_CONFIG_VERSION
        normalized["preprocessing"] = {"resize_policy": "stretch-bilinear-v1"}
    return normalized


def resume_critical_config(config: AppConfig) -> dict[str, Any]:
    """Return a copy of the path-independent scientific checkpoint contract."""

    return deepcopy(_resume_critical_config(config))


def create_checkpoint(
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Scheduler | None,
    scaler: torch.amp.GradScaler | None,
    completed_epoch: int,
    global_optimizer_step: int,
    best_metric: float,
    best_metric_epoch: int,
    best_val_psnr: float,
    epochs_since_improvement: int,
    history: TrainingHistory,
    config: AppConfig,
    train_loader_generator: torch.Generator,
) -> dict[str, Any]:
    """Create the versioned, resumable checkpoint dictionary."""

    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "amp_scaler_state": scaler.state_dict() if scaler is not None else None,
        "completed_epoch": completed_epoch,
        "global_optimizer_step": global_optimizer_step,
        "best_metric_name": PRIMARY_SELECTION_METRIC,
        "best_metric": best_metric,
        "best_metric_epoch": best_metric_epoch,
        "best_val_psnr": best_val_psnr,
        "epochs_since_improvement": epochs_since_improvement,
        "history": asdict(history),
        "effective_config": config.model_dump(mode="json"),
        "resume_critical_config": _resume_critical_config(config),
        "seed": config.runtime.seed,
        "model_parameter_count": count_trainable_parameters(model),
        "code_sha": _code_sha(),
        "dataset_identifier": config.dataset.identifier,
        "split_identifier": config.dataset.split_identifier,
        "metric_implementation_identifiers": METRIC_IMPLEMENTATIONS.copy(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_loader_generator_state": train_loader_generator.get_state().clone(),
    }


def save_checkpoint(checkpoint: Mapping[str, Any], filename: Path) -> None:
    """Persist a complete checkpoint dictionary."""

    filename.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(checkpoint), filename)
    LOGGER.info("Checkpoint saved", extra={"path": str(filename)})


_REQUIRED_CHECKPOINT_KEYS = {
    "format_version",
    "model_state",
    "optimizer_state",
    "scheduler_state",
    "amp_scaler_state",
    "completed_epoch",
    "global_optimizer_step",
    "best_metric_name",
    "best_metric",
    "best_metric_epoch",
    "best_val_psnr",
    "epochs_since_improvement",
    "history",
    "effective_config",
    "resume_critical_config",
    "seed",
    "model_parameter_count",
    "code_sha",
    "dataset_identifier",
    "split_identifier",
    "metric_implementation_identifiers",
    "torch_rng_state",
    "cuda_rng_state_all",
    "train_loader_generator_state",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_rng_tensor(name: str, value: Any) -> None:
    if not isinstance(value, Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
        raise CheckpointError(f"Checkpoint field '{name}' must be a one-dimensional uint8 tensor.")


def _probe_generator_state(
    name: str,
    state: Tensor,
    *,
    device: torch.device,
) -> None:
    """Operationally validate an RNG state without touching a live generator."""

    try:
        probe = torch.Generator(device=device)
        probe.set_state(state.detach().cpu())
    except (RuntimeError, ValueError, TypeError) as exc:
        raise CheckpointError(f"Checkpoint RNG state '{name}' is not operational: {exc}") from exc


def _validate_operational_rng_states(payload: Mapping[str, Any]) -> None:
    _probe_generator_state(
        "torch_rng_state",
        cast(Tensor, payload["torch_rng_state"]),
        device=torch.device("cpu"),
    )
    _probe_generator_state(
        "train_loader_generator_state",
        cast(Tensor, payload["train_loader_generator_state"]),
        device=torch.device("cpu"),
    )
    cuda_states = payload["cuda_rng_state_all"]
    if cuda_states is None or not torch.cuda.is_available():
        return
    if len(cuda_states) != torch.cuda.device_count():
        raise CheckpointError(
            "Checkpoint CUDA RNG state count does not match the available CUDA device count."
        )
    for index, state in enumerate(cuda_states):
        _probe_generator_state(
            f"cuda_rng_state_all[{index}]",
            state,
            device=torch.device(f"cuda:{index}"),
        )


def _validate_history(payload: Mapping[str, Any]) -> None:
    raw_history = payload["history"]
    if not isinstance(raw_history, Mapping):
        raise CheckpointError("Checkpoint field 'history' must be a mapping.")
    expected_fields = set(TrainingHistory.__dataclass_fields__)
    actual_fields = set(raw_history)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields.difference(actual_fields))
        extra = sorted(actual_fields.difference(expected_fields))
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if extra:
            details.append(f"unexpected {', '.join(extra)}")
        raise CheckpointError(
            f"Checkpoint training history fields are invalid: {'; '.join(details)}."
        )
    completed_epoch = cast(int, payload["completed_epoch"])
    for field_name in sorted(expected_fields):
        values = raw_history[field_name]
        if not isinstance(values, list) or not all(_is_number(value) for value in values):
            raise CheckpointError(
                f"Checkpoint history field '{field_name}' must be a list of numbers."
            )
        if len(values) != completed_epoch:
            raise CheckpointError(
                f"Checkpoint history field '{field_name}' has {len(values)} entries; "
                f"expected {completed_epoch}."
            )


def _checkpoint_config(payload: Mapping[str, Any]) -> AppConfig:
    raw_config = payload["effective_config"]
    if not isinstance(raw_config, Mapping):
        raise CheckpointError("Checkpoint field 'effective_config' must be a mapping.")
    try:
        return cast(AppConfig, AppConfig.model_validate(raw_config))
    except Exception as exc:
        raise CheckpointError(f"Checkpoint effective configuration is invalid: {exc}") from exc


def _validate_checkpoint_payload(payload: Mapping[str, Any]) -> None:
    missing = sorted(_REQUIRED_CHECKPOINT_KEYS.difference(payload))
    if missing:
        raise CheckpointError(
            "Checkpoint is not a complete resumable baseline checkpoint; "
            f"missing keys: {', '.join(missing)}"
        )
    if not _is_int(payload["format_version"]):
        raise CheckpointError("Checkpoint field 'format_version' must be an integer.")
    if payload["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            "Unsupported checkpoint format version "
            f"{payload['format_version']!r}; expected {CHECKPOINT_FORMAT_VERSION}."
        )
    for name in ("model_state", "optimizer_state"):
        if not isinstance(payload[name], Mapping) or not payload[name]:
            raise CheckpointError(f"Checkpoint field '{name}' must be a non-empty mapping.")
    for name in ("scheduler_state", "amp_scaler_state"):
        value = payload[name]
        if value is not None and not isinstance(value, Mapping):
            raise CheckpointError(f"Checkpoint field '{name}' must be a mapping or null.")
    for name in (
        "completed_epoch",
        "global_optimizer_step",
        "best_metric_epoch",
        "epochs_since_improvement",
        "model_parameter_count",
    ):
        value = payload[name]
        if not _is_int(value) or value < 0:
            raise CheckpointError(f"Checkpoint field '{name}' must be a non-negative integer.")
    if payload["best_metric_epoch"] > payload["completed_epoch"]:
        raise CheckpointError("'best_metric_epoch' cannot exceed 'completed_epoch'.")
    for name in ("best_metric", "best_val_psnr"):
        if not _is_number(payload[name]):
            raise CheckpointError(f"Checkpoint field '{name}' must be numeric.")
    if payload["best_metric_name"] != PRIMARY_SELECTION_METRIC:
        raise CheckpointError(f"Checkpoint primary metric must be '{PRIMARY_SELECTION_METRIC}'.")
    seed = payload["seed"]
    if seed is not None and (not _is_int(seed) or seed < 0):
        raise CheckpointError("Checkpoint field 'seed' must be a non-negative integer or null.")
    for name in ("code_sha", "dataset_identifier", "split_identifier"):
        value = payload[name]
        if value is not None and not isinstance(value, str):
            raise CheckpointError(f"Checkpoint field '{name}' must be a string or null.")
    metric_ids = payload["metric_implementation_identifiers"]
    if (
        not isinstance(metric_ids, Mapping)
        or set(metric_ids) != set(METRIC_IMPLEMENTATIONS)
        or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in metric_ids.items()
        )
    ):
        raise CheckpointError(
            "Checkpoint field 'metric_implementation_identifiers' must contain "
            "string identifiers for loss, psnr, and ssim."
        )
    _validate_rng_tensor("torch_rng_state", payload["torch_rng_state"])
    cuda_states = payload["cuda_rng_state_all"]
    if cuda_states is not None:
        if not isinstance(cuda_states, list):
            raise CheckpointError("'cuda_rng_state_all' must be a list of RNG tensors or null.")
        for state in cuda_states:
            _validate_rng_tensor("cuda_rng_state_all", state)
    _validate_rng_tensor(
        "train_loader_generator_state",
        payload["train_loader_generator_state"],
    )
    _validate_operational_rng_states(payload)
    _validate_history(payload)
    checkpoint_config = _checkpoint_config(payload)
    stored_resume_config = payload["resume_critical_config"]
    if not isinstance(stored_resume_config, Mapping):
        raise CheckpointError("Checkpoint field 'resume_critical_config' must be a mapping.")
    stored_version = _stored_resume_schema_version(stored_resume_config)
    expected_resume_config = _resume_critical_config(
        checkpoint_config, schema_version=stored_version
    )
    if dict(stored_resume_config) != expected_resume_config:
        raise CheckpointError(
            "Checkpoint resume-critical configuration is not the canonical representation "
            "of its effective configuration."
        )
    if payload["seed"] != checkpoint_config.runtime.seed:
        raise CheckpointError("Checkpoint seed disagrees with its effective configuration.")
    if payload["dataset_identifier"] != checkpoint_config.dataset.identifier:
        raise CheckpointError(
            "Checkpoint dataset identifier disagrees with its effective configuration."
        )
    if payload["split_identifier"] != checkpoint_config.dataset.split_identifier:
        raise CheckpointError(
            "Checkpoint split identifier disagrees with its effective configuration."
        )


def read_checkpoint(filename: Path, device: torch.device) -> dict[str, Any]:
    """Read and validate the checkpoint container without mutating runtime state."""

    if not filename.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {filename}")
    try:
        payload = torch.load(filename, map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"Unable to read checkpoint '{filename}': {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint must be a dictionary, not a model-only state.")
    _validate_checkpoint_payload(payload)
    return cast(dict[str, Any], payload)


def _resume_config_difference_paths(
    checkpoint_value: Any,
    active_value: Any,
    *,
    prefix: str = "",
) -> list[str]:
    if isinstance(checkpoint_value, Mapping) and isinstance(active_value, Mapping):
        paths: list[str] = []
        keys = sorted(set(checkpoint_value) | set(active_value))
        for key in keys:
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in checkpoint_value or key not in active_value:
                paths.append(path)
                continue
            paths.extend(
                _resume_config_difference_paths(
                    checkpoint_value[key],
                    active_value[key],
                    prefix=path,
                )
            )
        return paths
    if checkpoint_value != active_value:
        return [prefix]
    return []


def _validate_live_runtime_types(
    *,
    config: AppConfig,
    optimizer: Optimizer | None,
    scheduler: Scheduler | None,
) -> None:
    if optimizer is not None:
        expected_optimizer_type = (
            torch.optim.Adam if config.optimizer.type == "adam" else torch.optim.SGD
        )
        if not isinstance(optimizer, expected_optimizer_type):
            raise CheckpointError(
                f"Active optimizer type is incompatible with config: "
                f"expected {expected_optimizer_type.__name__}, "
                f"received {type(optimizer).__name__}."
            )
    if scheduler is not None:
        if config.scheduler.type == "StepLR":
            expected_scheduler_type: type[Scheduler] = torch.optim.lr_scheduler.StepLR
        else:
            expected_scheduler_type = ReduceLROnPlateau
        if not isinstance(scheduler, expected_scheduler_type):
            raise CheckpointError(
                f"Active scheduler type is incompatible with config: "
                f"expected {expected_scheduler_type.__name__}, "
                f"received {type(scheduler).__name__}."
            )


def _validate_optimizer_state_structure(
    checkpoint_state: Mapping[str, Any],
    optimizer: Optimizer,
) -> None:
    saved_groups = checkpoint_state.get("param_groups")
    saved_state = checkpoint_state.get("state")
    active_state = optimizer.state_dict()
    active_groups = active_state["param_groups"]
    if not isinstance(saved_groups, list) or not isinstance(saved_state, Mapping):
        raise CheckpointError("Checkpoint optimizer state has invalid containers.")
    if len(saved_groups) != len(active_groups):
        raise CheckpointError(
            "Checkpoint optimizer state has an incompatible parameter-group count."
        )
    for index, (saved_group, active_group) in enumerate(
        zip(saved_groups, active_groups, strict=True)
    ):
        if not isinstance(saved_group, Mapping):
            raise CheckpointError(f"Checkpoint optimizer parameter group {index} is not a mapping.")
        if set(saved_group) != set(active_group):
            raise CheckpointError(
                f"Checkpoint optimizer parameter group {index} has incompatible fields."
            )
        saved_parameters = saved_group.get("params")
        active_parameters = active_group["params"]
        if not isinstance(saved_parameters, list) or len(saved_parameters) != len(
            active_parameters
        ):
            raise CheckpointError(
                f"Checkpoint optimizer parameter group {index} has incompatible parameters."
            )


def _validate_state_structure(
    checkpoint_value: Any,
    active_value: Any,
    *,
    path: str,
) -> None:
    if isinstance(active_value, Mapping):
        if not isinstance(checkpoint_value, Mapping) or set(checkpoint_value) != set(active_value):
            raise CheckpointError(f"Checkpoint {path} has incompatible fields.")
        for key in active_value:
            _validate_state_structure(
                checkpoint_value[key],
                active_value[key],
                path=f"{path}.{key}",
            )
        return
    if isinstance(active_value, (list, tuple)):
        if not isinstance(checkpoint_value, type(active_value)) or len(checkpoint_value) != len(
            active_value
        ):
            raise CheckpointError(f"Checkpoint {path} has incompatible sequence structure.")
        for index, (checkpoint_item, active_item) in enumerate(
            zip(checkpoint_value, active_value, strict=True)
        ):
            _validate_state_structure(
                checkpoint_item,
                active_item,
                path=f"{path}[{index}]",
            )
        return
    if _is_number(active_value) and _is_number(checkpoint_value):
        return
    if type(checkpoint_value) is not type(active_value):
        raise CheckpointError(f"Checkpoint {path} has an incompatible value type.")


def _probe_checkpoint_states(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    *,
    optimizer: Optimizer | None,
    scheduler: Scheduler | None,
    scaler: torch.amp.GradScaler | None,
    restore_rng: bool,
    train_loader_generator: torch.Generator | None,
) -> None:
    """Exercise every potentially failing state operation away from live objects."""

    try:
        model_probe = deepcopy(model)
        model_probe.load_state_dict(checkpoint["model_state"], strict=True)
        if optimizer is not None:
            optimizer_state = cast(Mapping[str, Any], checkpoint["optimizer_state"])
            _validate_optimizer_state_structure(optimizer_state, optimizer)
            optimizer_probe = deepcopy(optimizer)
            optimizer_probe.load_state_dict(deepcopy(checkpoint["optimizer_state"]))
            for group in optimizer_probe.param_groups:
                for parameter in group["params"]:
                    parameter.grad = torch.zeros_like(parameter)
            optimizer_probe.step()
            optimizer_probe.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler_state = checkpoint["scheduler_state"]
            if not isinstance(scheduler_state, Mapping):
                raise CheckpointError("Checkpoint scheduler state must be a mapping.")
            _validate_state_structure(
                scheduler_state,
                scheduler.state_dict(),
                path="scheduler state",
            )
            scheduler_probe = deepcopy(scheduler)
            scheduler_probe.load_state_dict(deepcopy(dict(scheduler_state)))
        if scaler is not None:
            scaler_state = checkpoint["amp_scaler_state"]
            if not isinstance(scaler_state, Mapping):
                raise CheckpointError("Checkpoint AMP scaler state must be a mapping.")
            scaler_probe = deepcopy(scaler)
            scaler_probe.load_state_dict(deepcopy(dict(scaler_state)))
        if restore_rng:
            if train_loader_generator is None:
                raise CheckpointError("Training DataLoader generator is unavailable.")
            _probe_generator_state(
                "train_loader_generator_state",
                cast(Tensor, checkpoint["train_loader_generator_state"]),
                device=train_loader_generator.device,
            )
    except CheckpointError:
        raise
    except (RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise CheckpointError(f"Checkpoint state failed atomic preflight: {exc}") from exc


def _snapshot_runtime_state(
    model: nn.Module,
    *,
    optimizer: Optimizer | None,
    scheduler: Scheduler | None,
    scaler: torch.amp.GradScaler | None,
    restore_rng: bool,
    train_loader_generator: torch.Generator | None,
) -> _RuntimeStateSnapshot:
    """Deep-copy every live state that an accepted checkpoint may mutate."""

    return _RuntimeStateSnapshot(
        model_state=deepcopy(model.state_dict()),
        optimizer_state=deepcopy(optimizer.state_dict()) if optimizer is not None else None,
        scheduler_state=deepcopy(scheduler.state_dict()) if scheduler is not None else None,
        scaler_state=deepcopy(scaler.state_dict()) if scaler is not None else None,
        loader_generator_state=(
            train_loader_generator.get_state().clone()
            if restore_rng and train_loader_generator is not None
            else None
        ),
        torch_rng_state=torch.get_rng_state().clone() if restore_rng else None,
        cuda_rng_state_all=(
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if restore_rng and torch.cuda.is_available()
            else None
        ),
    )


def _rollback_runtime_state(
    snapshot: _RuntimeStateSnapshot,
    model: nn.Module,
    *,
    optimizer: Optimizer | None,
    scheduler: Scheduler | None,
    scaler: torch.amp.GradScaler | None,
    train_loader_generator: torch.Generator | None,
) -> list[str]:
    errors: list[str] = []

    def attempt(label: str, operation: Any) -> None:
        try:
            operation()
        except Exception as exc:  # pragma: no cover - catastrophic rollback failure
            errors.append(f"{label}: {exc}")

    attempt("model", lambda: model.load_state_dict(snapshot.model_state, strict=True))
    if optimizer is not None and snapshot.optimizer_state is not None:
        attempt("optimizer", lambda: optimizer.load_state_dict(snapshot.optimizer_state))
    if scheduler is not None and snapshot.scheduler_state is not None:
        attempt("scheduler", lambda: scheduler.load_state_dict(snapshot.scheduler_state))
    if scaler is not None and snapshot.scaler_state is not None:
        attempt("AMP scaler", lambda: scaler.load_state_dict(snapshot.scaler_state))
    if train_loader_generator is not None and snapshot.loader_generator_state is not None:
        attempt(
            "training loader generator",
            lambda: train_loader_generator.set_state(snapshot.loader_generator_state),
        )
    if snapshot.torch_rng_state is not None:
        attempt("CPU RNG", lambda: torch.set_rng_state(snapshot.torch_rng_state))
    if snapshot.cuda_rng_state_all is not None and torch.cuda.is_available():
        attempt("CUDA RNG", lambda: torch.cuda.set_rng_state_all(snapshot.cuda_rng_state_all))
    return errors


def _validate_checkpoint_compatibility(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    *,
    config: AppConfig | None,
    optimizer: Optimizer | None,
    scheduler: Scheduler | None,
    scaler: torch.amp.GradScaler | None,
    restore_rng: bool,
    train_loader_generator: torch.Generator | None,
) -> None:
    checkpoint_config = _checkpoint_config(checkpoint)
    if checkpoint_config.output_contract.model_dump(mode="json") != INITIAL_OUTPUT_CONTRACT:
        raise CheckpointError("Checkpoint output contract is incompatible with this baseline.")
    resume_objects_supplied = (
        any(value is not None for value in (optimizer, scheduler, scaler)) or restore_rng
    )
    if resume_objects_supplied and config is None:
        raise CheckpointError(
            "Resume-critical compatibility requires the active typed configuration."
        )
    if config is not None:
        if config.training.epochs < checkpoint["completed_epoch"]:
            raise CheckpointError(
                "Active target epoch count cannot be below the checkpoint's completed epoch."
            )
        checkpoint_resume_config = cast(
            Mapping[str, Any],
            checkpoint["resume_critical_config"],
        )
        checkpoint_resume_config = _normalized_resume_critical_config(checkpoint_resume_config)
        active_resume_config = _resume_critical_config(config)
        differences = _resume_config_difference_paths(
            checkpoint_resume_config,
            active_resume_config,
        )
        if differences:
            raise CheckpointError(
                "Checkpoint resume-critical configuration mismatch: " + ", ".join(differences)
            )
        _validate_live_runtime_types(
            config=config,
            optimizer=optimizer,
            scheduler=scheduler,
        )
    for attribute in ("in_channels", "out_channels", "base_features"):
        expected = getattr(checkpoint_config.model, attribute)
        actual = getattr(model, attribute, None)
        if actual != expected:
            raise CheckpointError(
                f"Checkpoint model configuration is incompatible: "
                f"{attribute}={expected!r}, active model has {actual!r}."
            )
    expected_count = count_trainable_parameters(model)
    if checkpoint["model_parameter_count"] != expected_count:
        raise CheckpointError(
            "Checkpoint model parameter count is incompatible: "
            f"{checkpoint['model_parameter_count']} != {expected_count}."
        )
    active_state = model.state_dict()
    checkpoint_state = cast(Mapping[str, Any], checkpoint["model_state"])
    if set(active_state) != set(checkpoint_state):
        raise CheckpointError("Checkpoint model-state keys are incompatible with the active model.")
    for name, active_tensor in active_state.items():
        saved_tensor = checkpoint_state[name]
        if not isinstance(saved_tensor, Tensor):
            raise CheckpointError(f"Checkpoint model-state entry '{name}' must be a tensor.")
        if saved_tensor.shape != active_tensor.shape or saved_tensor.dtype != active_tensor.dtype:
            raise CheckpointError(
                f"Checkpoint model-state entry '{name}' has incompatible shape or dtype."
            )
    if optimizer is not None:
        optimizer_state = cast(Mapping[str, Any], checkpoint["optimizer_state"])
        if "state" not in optimizer_state or "param_groups" not in optimizer_state:
            raise CheckpointError("Checkpoint optimizer state is incomplete.")
    if scheduler is not None and checkpoint["scheduler_state"] is None:
        raise CheckpointError("Checkpoint does not contain scheduler state.")
    if scaler is not None and checkpoint["amp_scaler_state"] is None:
        raise CheckpointError("Checkpoint does not contain AMP scaler state.")
    if restore_rng and train_loader_generator is None:
        raise CheckpointError(
            "Resuming requires a training DataLoader with a restorable torch.Generator."
        )
    _probe_checkpoint_states(
        checkpoint,
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        restore_rng=restore_rng,
        train_loader_generator=train_loader_generator,
    )


def load_checkpoint(
    model: nn.Module,
    filename: Path,
    device: torch.device,
    *,
    optimizer: Optimizer | None = None,
    scheduler: Scheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    restore_rng: bool = False,
    train_loader_generator: torch.Generator | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Atomically load a validated checkpoint or leave every live state unchanged."""

    checkpoint = read_checkpoint(filename, device)
    snapshot = _snapshot_runtime_state(
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        restore_rng=restore_rng,
        train_loader_generator=train_loader_generator,
    )
    _validate_checkpoint_compatibility(
        checkpoint,
        model,
        config=config,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        restore_rng=restore_rng,
        train_loader_generator=train_loader_generator,
    )
    try:
        model.load_state_dict(deepcopy(checkpoint["model_state"]), strict=True)
        if optimizer is not None:
            optimizer.load_state_dict(deepcopy(checkpoint["optimizer_state"]))
        if scheduler is not None:
            scheduler.load_state_dict(deepcopy(checkpoint["scheduler_state"]))
        if scaler is not None:
            scaler.load_state_dict(deepcopy(checkpoint["amp_scaler_state"]))
        if restore_rng:
            if train_loader_generator is None:  # guarded before mutation
                raise CheckpointError("Training DataLoader generator is unavailable.")
            train_loader_generator.set_state(checkpoint["train_loader_generator_state"].cpu())
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
            cuda_states = checkpoint["cuda_rng_state_all"]
            if cuda_states is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    except Exception as exc:
        rollback_errors = _rollback_runtime_state(
            snapshot,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            train_loader_generator=train_loader_generator,
        )
        rollback_detail = (
            f" Rollback failures: {'; '.join(rollback_errors)}." if rollback_errors else ""
        )
        raise CheckpointError(
            f"Checkpoint live restoration failed and was rolled back: {exc}.{rollback_detail}"
        ) from exc
    LOGGER.info("Checkpoint loaded", extra={"path": str(filename)})
    return checkpoint


def _history_from_checkpoint(checkpoint: Mapping[str, Any]) -> TrainingHistory:
    raw = checkpoint["history"]
    try:
        return TrainingHistory(**cast(Mapping[str, list[float]], raw))
    except TypeError as exc:
        raise CheckpointError(f"Checkpoint training history is incompatible: {exc}") from exc


def _amp_state(
    config: AppConfig,
    device: torch.device,
) -> tuple[torch.dtype | None, torch.amp.GradScaler | None]:
    use_amp = config.training.mixed_precision and device.type == "cuda"
    if not use_amp:
        return None, None
    return torch.float16, torch.amp.GradScaler("cuda", enabled=True)


def _require_training_loader_generator(
    train_loader: DataLoader[Batch],
) -> torch.Generator:
    """Return the loader generator needed for shuffle and worker-seed continuation.

    PyTorch derives each new iterator's worker base seed from this generator
    when ``num_workers`` is positive. Restoring it before the next iterator
    therefore continues both shuffled sample order and supported torch-RNG
    transform seeding at the next epoch boundary.
    """

    generator = train_loader.generator
    if not isinstance(generator, torch.Generator):
        raise CheckpointError(
            "Training requires a DataLoader with an explicit torch.Generator "
            "so resumable shuffle and worker seed state can be checkpointed."
        )
    return generator


def plot_metrics(history: TrainingHistory, model_dir: Path) -> Path | None:
    """Persist a loss/PSNR/SSIM history figure when matplotlib is installed."""

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.warning("matplotlib unavailable; skipping metrics plot")
        return None

    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "metrics_figure.png"
    counter = 1
    while save_path.exists():
        save_path = model_dir / f"metrics_figure_{counter}.png"
        counter += 1

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    series = (
        (history.train_losses, history.val_losses, "Loss"),
        (history.train_psnrs, history.val_psnrs, "PSNR"),
        (history.train_ssims, history.val_ssims, "SSIM"),
    )
    for axis, (train_values, val_values, title) in zip(axes, series, strict=True):
        axis.plot(train_values, label="Train")
        axis.plot(val_values, label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Completed epoch")
        axis.legend()
        axis.grid(True)
    figure.tight_layout()
    figure.savefig(save_path)
    plt.close(figure)
    return save_path


def train_model(
    config: AppConfig,
    device: torch.device,
    *,
    dataloaders: LoaderTriplet | None = None,
    model: GrayToColorUNet | None = None,
    resume: bool = True,
    plot: bool = True,
) -> TrainingSummary:
    """Train or resume to the configured total epoch count, then test the best state."""

    train_loader, val_loader, test_loader = dataloaders or get_dataloaders(config)
    train_loader_generator = _require_training_loader_generator(train_loader)
    model = (model or build_model(config)).to(device)
    optimizer, scheduler = setup_optimizer_scheduler(model, config)
    autocast_dtype, scaler = _amp_state(config, device)
    best_path, last_path = _checkpoint_paths(config)

    history = TrainingHistory()
    completed_epoch = 0
    global_optimizer_step = 0
    best_val_loss = float("inf")
    best_val_psnr = 0.0
    best_metric_epoch = 0
    epochs_since_improvement = 0

    if resume and last_path.exists():
        checkpoint = load_checkpoint(
            model,
            last_path,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=True,
            train_loader_generator=train_loader_generator,
            config=config,
        )
        completed_epoch = int(checkpoint["completed_epoch"])
        global_optimizer_step = int(checkpoint["global_optimizer_step"])
        best_val_loss = float(checkpoint["best_metric"])
        best_val_psnr = float(checkpoint["best_val_psnr"])
        best_metric_epoch = int(checkpoint["best_metric_epoch"])
        epochs_since_improvement = int(checkpoint["epochs_since_improvement"])
        history = _history_from_checkpoint(checkpoint)

    for epoch in range(completed_epoch + 1, config.training.epochs + 1):
        train_result = train_one_epoch(
            model,
            device,
            train_loader,
            optimizer,
            config,
            scaler=scaler,
            autocast_dtype=autocast_dtype,
        )
        validation_result = evaluate_loader(
            model,
            device,
            val_loader,
            config,
            autocast_dtype=autocast_dtype,
        )
        global_optimizer_step += train_result.optimizer_steps
        completed_epoch = epoch

        history.train_losses.append(train_result.loss)
        history.val_losses.append(validation_result.loss)
        history.train_psnrs.append(train_result.psnr)
        history.val_psnrs.append(validation_result.psnr)
        history.train_ssims.append(train_result.ssim)
        history.val_ssims.append(validation_result.ssim)

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(validation_result.loss)
        else:
            scheduler.step()

        improved = validation_result.loss < best_val_loss
        if improved:
            best_val_loss = validation_result.loss
            best_val_psnr = validation_result.psnr
            best_metric_epoch = epoch
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        checkpoint = create_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            completed_epoch=completed_epoch,
            global_optimizer_step=global_optimizer_step,
            best_metric=best_val_loss,
            best_metric_epoch=best_metric_epoch,
            best_val_psnr=best_val_psnr,
            epochs_since_improvement=epochs_since_improvement,
            history=history,
            config=config,
            train_loader_generator=train_loader_generator,
        )
        save_checkpoint(checkpoint, last_path)
        if improved:
            save_checkpoint(checkpoint, best_path)

        if (
            config.training.early_stopping
            and epochs_since_improvement >= config.training.early_stopping_patience
        ):
            break

    if not best_path.exists():
        raise CheckpointError("No best checkpoint exists for final test evaluation.")
    load_checkpoint(model, best_path, device, config=config)
    test_result = evaluate_loader(
        model,
        device,
        test_loader,
        config,
        autocast_dtype=autocast_dtype,
    )
    metrics_plot = plot_metrics(history, config.model.path) if plot else None
    return TrainingSummary(
        history=history,
        best_checkpoint=best_path,
        last_checkpoint=last_path,
        best_val_loss=best_val_loss,
        best_val_psnr=best_val_psnr,
        best_metric_epoch=best_metric_epoch,
        epochs_completed=completed_epoch,
        global_optimizer_step=global_optimizer_step,
        test_loss=test_result.loss,
        test_psnr=test_result.psnr,
        test_ssim=test_result.ssim,
        test_sample_count=test_result.sample_count,
        metrics_plot=metrics_plot,
    )


def evaluate_model(
    config: AppConfig,
    device: torch.device,
    *,
    dataloaders: LoaderTriplet | None = None,
    checkpoint: Path | None = None,
    model: GrayToColorUNet | None = None,
) -> EvaluationResult:
    """Evaluate a complete checkpoint on the configured test split."""

    _, _, test_loader = dataloaders or get_dataloaders(config)
    model = (model or build_model(config)).to(device)
    best_path, _ = _checkpoint_paths(config)
    checkpoint_path = checkpoint or best_path
    load_checkpoint(model, checkpoint_path, device, config=config)
    autocast_dtype, _ = _amp_state(config, device)
    result = evaluate_loader(
        model,
        device,
        test_loader,
        config,
        autocast_dtype=autocast_dtype,
    )
    return EvaluationResult(
        loss=result.loss,
        psnr=result.psnr,
        ssim=result.ssim,
        sample_count=result.sample_count,
    )


__all__ = [
    "ALLOWED_RESUME_CONFIG_DIFFERENCES",
    "CHECKPOINT_FORMAT_VERSION",
    "METRIC_IMPLEMENTATIONS",
    "PRIMARY_SELECTION_METRIC",
    "RESUME_CRITICAL_CONFIG_VERSION",
    "CheckpointError",
    "EpochResult",
    "EvaluationResult",
    "TrainingHistory",
    "TrainingSummary",
    "build_model",
    "build_spatial_transform",
    "create_checkpoint",
    "evaluate_loader",
    "evaluate_model",
    "get_dataloaders",
    "load_checkpoint",
    "plot_metrics",
    "read_checkpoint",
    "resume_critical_config",
    "save_checkpoint",
    "setup_optimizer_scheduler",
    "train_model",
    "train_one_epoch",
]
