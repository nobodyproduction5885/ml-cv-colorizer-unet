"""Typed configuration models and loaders for the Image Colorizer app."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, MutableMapping
from copy import deepcopy
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
)

from .preprocessing import ResizePolicy

DEFAULT_CONFIG_RESOURCE = "default_config.json"
ENV_PREFIX = "IMAGE_COLORIZER__"


class ConfigError(RuntimeError):
    """Raised when configuration loading fails."""


class DataDirectories(BaseModel):
    """Directory structure for dataset assets."""

    model_config = ConfigDict(extra="forbid")

    train: Path
    val: Path
    test: Path
    play_data: Path
    play_data_output: Path
    stage_data: Path


class DirectoriesConfig(BaseModel):
    """Top-level directory configuration."""

    model_config = ConfigDict(extra="forbid")

    data: DataDirectories
    models: Path
    config: Path
    tests: Path


class ModelConfig(BaseModel):
    """Model metadata and storage location."""

    model_config = ConfigDict(extra="forbid")

    name: str
    architecture: str
    path: Path
    file_name: str
    in_channels: Literal[1] = 1
    out_channels: Literal[3] = 3
    base_features: PositiveInt = 16


class OutputContractConfig(BaseModel):
    """Explicit image-domain contract for the initial RGB baseline."""

    model_config = ConfigDict(extra="forbid")

    target_representation: Literal["RGB"] = "RGB"
    input_range: Literal["[0, 1]"] = "[0, 1]"
    target_range: Literal["[0, 1]"] = "[0, 1]"
    model_output_range: Literal["[0, 1]"] = "[0, 1]"
    output_activation: Literal["sigmoid"] = "sigmoid"


class PreprocessingConfig(BaseModel):
    """Versioned spatial policy shared by every RGB-target consumer."""

    model_config = ConfigDict(extra="forbid")

    resize_policy: ResizePolicy = "stretch-bilinear-v1"


class TrainingConfig(BaseModel):
    """Training hyper-parameters and dataset augmentation options."""

    model_config = ConfigDict(extra="forbid")

    epochs: PositiveInt
    batch_size: PositiveInt
    accumulation_steps: PositiveInt = 1
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = False
    shuffle: bool = True
    early_stopping: bool = False
    early_stopping_patience: PositiveInt = 1
    step_decrease_interval: PositiveInt
    img_height: PositiveInt
    img_width: PositiveInt
    augmentations: list[
        Literal["horizontal_flip", "vertical_flip", "random_rotation", "gaussian_blur"]
    ] = Field(default_factory=list)
    mixed_precision: bool = False


class LossConfig(BaseModel):
    """Typed composition of the baseline pixel-domain objective."""

    model_config = ConfigDict(extra="forbid")

    l1_weight: float = Field(default=1.0, ge=0.0)
    mse_weight: float = Field(default=1.0, ge=0.0)


class OptimizerParams(BaseModel):
    """Optimizer parameters."""

    model_config = ConfigDict(extra="forbid")

    lr: PositiveFloat
    weight_decay: float = Field(default=0.0, ge=0.0)


class OptimizerConfig(BaseModel):
    """Optimizer selection."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["adam", "sgd"]
    params: OptimizerParams


class ReduceLROnPlateauParams(BaseModel):
    """Parameters for ReduceLROnPlateau scheduler."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["max", "min"]
    factor: float = Field(gt=0.0, lt=1.0)
    patience: PositiveInt


class StepLRParams(BaseModel):
    """Parameters for StepLR scheduler."""

    model_config = ConfigDict(extra="forbid")

    step_size: PositiveInt
    gamma: float = Field(gt=0.0, lt=1.0)


class ReduceLROnPlateauConfig(BaseModel):
    """ReduceLROnPlateau scheduler configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["ReduceLROnPlateau"]
    params: ReduceLROnPlateauParams


class StepLRConfig(BaseModel):
    """StepLR scheduler configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["StepLR"]
    params: StepLRParams


SchedulerConfig = ReduceLROnPlateauConfig | StepLRConfig


class PsnrConfig(BaseModel):
    """Configuration for PSNR metric calculation."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_pixel: PositiveFloat = 1.0
    eps: PositiveFloat = 1e-10
    reduction: Literal["mean", "none"] = "mean"


class SsimConfig(BaseModel):
    """Configuration for the documented Gaussian-window SSIM implementation."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    data_range: PositiveFloat = 1.0
    window_size: PositiveInt = 11
    sigma: PositiveFloat = 1.5


class MetricsConfig(BaseModel):
    """Metrics configuration."""

    model_config = ConfigDict(extra="forbid")

    psnr: PsnrConfig
    ssim: SsimConfig = Field(default_factory=SsimConfig)


class DatasetMetadataConfig(BaseModel):
    """Identifiers persisted in checkpoints; nullable for synthetic runs."""

    model_config = ConfigDict(extra="forbid")

    identifier: str | None = None
    split_identifier: str | None = None


class LoggingConfig(BaseModel):
    """Runtime logging configuration."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] = "INFO"
    timestamp_format: str = "%Y-%m-%d %H:%M:%S"


class RuntimeConfig(BaseModel):
    """Execution environment configuration."""

    model_config = ConfigDict(extra="forbid")

    seed: NonNegativeInt | None = None
    deterministic_algorithms: bool = True
    cudnn_benchmark: bool = False
    preferred_device: Literal["auto", "cpu", "cuda"] = "auto"
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class AppConfig(BaseModel):
    """Root application configuration."""

    model_config = ConfigDict(extra="forbid")

    directories: DirectoriesConfig
    model: ModelConfig
    output_contract: OutputContractConfig = Field(default_factory=OutputContractConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    training: TrainingConfig
    loss: LossConfig = Field(default_factory=LossConfig)
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    metrics: MetricsConfig
    dataset: DatasetMetadataConfig = Field(default_factory=DatasetMetadataConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_app_config(
    *,
    config_path: Path | str | None = None,
    env_file: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load configuration from JSON and apply environment overrides."""

    path = Path(config_path) if config_path else None
    raw_data = _read_config_json(path) if path is not None else _read_packaged_config_json()

    if environ is None:
        effective_env = dict(os.environ)
    else:
        effective_env = dict(environ)

    if env_file:
        env_values = _read_env_file(Path(env_file))
        effective_env.update(env_values)
    elif path is not None:
        default_env = path.parent.parent / ".env"
        if default_env.exists():
            effective_env.update(_read_env_file(default_env))

    merged_config = _apply_environment_overrides(raw_data, effective_env.items())

    try:
        return cast(AppConfig, AppConfig.model_validate(merged_config))
    except ValidationError as exc:  # pragma: no cover - validation errors are deterministic
        raise ConfigError(str(exc)) from exc


def _read_config_json(path: Path) -> dict[str, Any]:
    """Read a JSON configuration document from disk."""

    try:
        with path.open("r", encoding="utf-8") as file:
            return cast(dict[str, Any], json.load(file))
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found at path: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Failed to decode JSON from config file {path}: {exc}") from exc


def _read_packaged_config_json() -> dict[str, Any]:
    """Read the installation-safe default configuration package resource."""

    resource = files("image_colorizer").joinpath(DEFAULT_CONFIG_RESOURCE)
    try:
        with resource.open("r", encoding="utf-8") as file:
            return cast(dict[str, Any], json.load(file))
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Packaged default configuration is missing: {DEFAULT_CONFIG_RESOURCE}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Packaged default configuration is invalid: {exc}") from exc


def _read_env_file(path: Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` pairs from a dotenv-style override file."""

    if not path.exists():
        return {}

    values: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as env_file:
        for line in env_file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            values[key.strip()] = value.strip()
    return values


ConfigPathToken = str | int


def _apply_environment_overrides(
    config: Mapping[str, Any],
    overrides: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    """Apply ``IMAGE_COLORIZER__``-prefixed overrides to a config mapping."""

    mutated = cast(MutableMapping[str, Any], deepcopy(config))
    for key, value in overrides:
        if not key.startswith(ENV_PREFIX):
            continue
        tokens = _tokenize_override_path(key)
        parsed_value = _parse_env_value(value)
        _set_nested_value(mutated, tokens, parsed_value)
    return cast(dict[str, Any], mutated)


def _tokenize_override_path(raw_key: str) -> list[ConfigPathToken]:
    """Convert an environment variable name into config path tokens."""

    raw_path = raw_key[len(ENV_PREFIX) :]
    tokens: list[ConfigPathToken] = []
    for segment in raw_path.split("__"):
        stripped = segment.strip()
        if not stripped:
            continue
        if stripped.isdigit():
            tokens.append(int(stripped))
        else:
            tokens.append(stripped.lower())
    return tokens


def _parse_env_value(value: str) -> Any:
    """Attempt to preserve native JSON types when parsing environment overrides."""

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _set_nested_value(
    config: MutableMapping[str, Any],
    path_tokens: list[ConfigPathToken],
    value: Any,
) -> None:
    """Assign ``value`` inside ``config`` at the location described by ``path_tokens``."""

    if not path_tokens:
        msg = "Environment override did not contain any path segments."
        raise ConfigError(msg)

    current: Any = config
    for index, token in enumerate(path_tokens[:-1]):
        next_token = path_tokens[index + 1]
        if isinstance(token, int):
            current = _navigate_list(current, token, next_token)
        else:
            current = _navigate_mapping(current, token, next_token)

    final_token = path_tokens[-1]
    if isinstance(final_token, int):
        target_list = _ensure_list_container(current)
        _ensure_list_size(target_list, final_token)
        target_list[final_token] = value
    else:
        target_mapping = _ensure_mapping_container(current)
        target_mapping[final_token] = value


def _navigate_mapping(
    current: Any,
    token: str,
    next_token: ConfigPathToken,
) -> MutableMapping[str, Any] | list[Any]:
    """Traverse or create a mapping entry for the next path segment."""

    mapping = _ensure_mapping_container(current)
    existing = mapping.get(token)

    if isinstance(next_token, int):
        if existing is None:
            new_list: list[Any] = []
            mapping[token] = new_list
            return new_list
        if isinstance(existing, list):
            return existing
        raise ConfigError("Environment override expected a list but found a different value.")

    if existing is None:
        new_mapping: dict[str, Any] = {}
        mapping[token] = new_mapping
        return new_mapping
    if isinstance(existing, MutableMapping):
        return existing
    raise ConfigError("Environment override expected a mapping but found a different value.")


def _navigate_list(
    current: Any,
    token: int,
    next_token: ConfigPathToken,
) -> MutableMapping[str, Any] | list[Any]:
    """Traverse or create list entries during nested assignment."""

    lst = _ensure_list_container(current)
    _ensure_list_size(lst, token)
    candidate = lst[token]

    if isinstance(next_token, int):
        if candidate is None:
            new_list: list[Any] = []
            lst[token] = new_list
            return new_list
        if isinstance(candidate, list):
            return candidate
        raise ConfigError(
            "Environment override expected nested list entries but found a different value."
        )

    if candidate is None:
        new_mapping: dict[str, Any] = {}
        lst[token] = new_mapping
        return new_mapping
    if isinstance(candidate, MutableMapping):
        return candidate
    raise ConfigError("Environment override expected a mapping but found a different value.")


def _ensure_mapping_container(current: Any) -> MutableMapping[str, Any]:
    """Validate that ``current`` is a mapping suitable for nested assignment."""

    if isinstance(current, MutableMapping):
        return current
    raise ConfigError("Expected a mapping while applying environment overrides.")


def _ensure_list_container(current: Any) -> list[Any]:
    """Validate that ``current`` is a list suitable for indexed assignment."""

    if isinstance(current, list):
        return current
    raise ConfigError("Expected a list while applying environment overrides.")


def _ensure_list_size(values: list[Any], index: int) -> None:
    """Grow ``values`` to ensure ``index`` is valid."""

    if index < 0:
        raise ConfigError("Negative indices are not supported in environment overrides.")
    while len(values) <= index:
        values.append(None)


__all__ = [
    "DEFAULT_CONFIG_RESOURCE",
    "ENV_PREFIX",
    "AppConfig",
    "ConfigError",
    "DatasetMetadataConfig",
    "LoggingConfig",
    "LossConfig",
    "OutputContractConfig",
    "PreprocessingConfig",
    "ResizePolicy",
    "RuntimeConfig",
    "load_app_config",
]
