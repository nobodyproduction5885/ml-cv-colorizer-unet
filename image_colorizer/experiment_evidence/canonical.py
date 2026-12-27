"""Canonical serialization and identity functions for experiment evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from image_colorizer.data_preparation.canonical import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    write_canonical_json,
)

from .schemas import (
    EXPERIMENT_ALGORITHM_VERSION,
    EXPERIMENT_SCHEMA_VERSION,
    SEMANTIC_CONFIG_VERSION,
    EffectiveExperimentConfiguration,
    PreparedDatasetBinding,
    RootExperimentManifest,
)


class ExperimentEvidenceError(RuntimeError):
    """Raised when experiment construction cannot produce trustworthy evidence."""


class ExperimentValidationError(RuntimeError):
    """Raised for every independent experiment-validation failure."""


def load_canonical_model[ModelType: BaseModel](
    path: Path,
    model_type: type[ModelType],
    *,
    validation_error: type[RuntimeError] = ExperimentValidationError,
) -> ModelType:
    """Load one canonical JSON model with clear experiment version errors."""

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise validation_error(f"Unable to read JSON artifact '{path}': {exc}") from exc
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise validation_error(f"Invalid JSON artifact '{path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise validation_error(f"JSON artifact must be an object: {path}")
    if model_type is RootExperimentManifest:
        schema = raw.get("schema_version")
        if schema not in {2, EXPERIMENT_SCHEMA_VERSION}:
            raise validation_error(
                "Unsupported experiment schema version "
                f"{schema!r}; supported versions are 2 and {EXPERIMENT_SCHEMA_VERSION}."
            )
        algorithm = raw.get("experiment_algorithm_version")
        expected_algorithm = f"colorizer-experiment-v{schema}"
        if algorithm != expected_algorithm:
            raise validation_error(
                "Unsupported experiment algorithm version "
                f"{algorithm!r}; expected {expected_algorithm!r}."
            )
    if model_type is EffectiveExperimentConfiguration:
        schema = raw.get("schema_version")
        if schema not in {2, SEMANTIC_CONFIG_VERSION}:
            raise validation_error(
                "Unsupported semantic configuration schema version "
                f"{schema!r}; supported versions are 2 and {SEMANTIC_CONFIG_VERSION}."
            )
        app_config = raw.get("app_config")
        if not isinstance(app_config, dict):
            raise validation_error("Effective app_config must be an object.")
        if schema == 2 and "preprocessing" in app_config:
            raise validation_error(
                "Frozen semantic-config schema v2 must not contain preprocessing."
            )
        if schema == SEMANTIC_CONFIG_VERSION and "preprocessing" not in app_config:
            raise validation_error("Semantic-config schema v3 requires explicit preprocessing.")
    try:
        model = cast(ModelType, model_type.model_validate(raw))
    except ValidationError as exc:
        raise validation_error(f"Invalid JSON artifact '{path}': {exc}") from exc
    canonical_value: Any = raw if raw.get("schema_version") == 2 else model
    if raw_bytes != canonical_json_bytes(canonical_value):
        raise validation_error(f"JSON artifact is not canonical: {path}")
    return model


def semantic_configuration_hash(
    effective_config: EffectiveExperimentConfiguration,
) -> str:
    """Hash canonical path-independent scientific and policy configuration."""

    return sha256_bytes(canonical_json_bytes(effective_config))


def semantic_experiment_id(
    *,
    dataset_binding: PreparedDatasetBinding,
    semantic_config_hash: str,
    code_sha: str | None,
    model_architecture: str,
    model_parameter_count: int,
    metric_implementations: dict[str, str],
    baseline_implementations: dict[str, str],
    experiment_schema_version: int = EXPERIMENT_SCHEMA_VERSION,
    experiment_algorithm_version: str = EXPERIMENT_ALGORITHM_VERSION,
) -> str:
    """Hash only deterministic scientific identity, excluding run measurements."""

    return sha256_bytes(
        canonical_json_bytes(
            {
                "experiment_schema_version": experiment_schema_version,
                "experiment_algorithm_version": experiment_algorithm_version,
                "prepared_canonical_split_hash": dataset_binding.canonical_split_hash,
                "prepared_root_manifest_sha256": dataset_binding.root_manifest_sha256,
                "semantic_configuration_hash": semantic_config_hash,
                "code_sha": code_sha,
                "model_architecture": model_architecture,
                "model_parameter_count": model_parameter_count,
                "metric_implementations": metric_implementations,
                "baseline_implementations": baseline_implementations,
            }
        )
    )


def bundle_integrity_hash(root: RootExperimentManifest) -> str:
    """Hash the complete canonical root except the integrity field itself."""

    identity: dict[str, Any] = root.model_dump(
        mode="json",
        exclude={"bundle_integrity_hash"},
    )
    return sha256_bytes(canonical_json_bytes(identity))


__all__ = [
    "ExperimentEvidenceError",
    "ExperimentValidationError",
    "bundle_integrity_hash",
    "canonical_json_bytes",
    "load_canonical_model",
    "semantic_configuration_hash",
    "semantic_experiment_id",
    "sha256_bytes",
    "sha256_file",
    "write_canonical_json",
]
