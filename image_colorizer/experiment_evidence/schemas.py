"""Strict versioned schemas for deterministic experiment evidence bundles."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from image_colorizer.configuration import AppConfig
from image_colorizer.data_preparation.schemas import (
    SplitCounts,
    normalize_relative_posix_path,
)

EXPERIMENT_SCHEMA_VERSION = 3
EXPERIMENT_ALGORITHM_VERSION = "colorizer-experiment-v3"
FAILURE_SELECTION_VERSION = "lowest-model-psnr-v1"
GRID_ALGORITHM_VERSION = "five-panel-failure-grid-v1"
SEMANTIC_CONFIG_VERSION = 3
BUNDLE_INTEGRITY_VERSION = "canonical-artifact-bundle-sha256-v1"
RUNTIME_MEASUREMENT_VERSION = "perf-counter-tracemalloc-v2"
PUBLICATION_VERSION = "owned-staging-atomic-no-replace-v1"
TOOL_VERSION = "0.1.0a0"
METRIC_TOLERANCE = 1e-6
GRID_SEPARATOR_WIDTH = 2
GRID_SEPARATOR_RGB = (255, 0, 255)

EXPERIMENT_MANIFEST_PATH = "experiment.json"
EFFECTIVE_CONFIG_PATH = "config/effective-config.json"
BEST_CHECKPOINT_PATH = "checkpoints/best.pt"
LAST_CHECKPOINT_PATH = "checkpoints/last.pt"
HISTORY_PATH = "metrics/history.json"
SAMPLES_PATH = "metrics/samples.json"
FAILURES_PATH = "selections/failures.json"
GRID_PATH = "grids/comparison.png"

FIXED_ARTIFACT_PATHS = (
    EFFECTIVE_CONFIG_PATH,
    BEST_CHECKPOINT_PATH,
    LAST_CHECKPOINT_PATH,
    HISTORY_PATH,
    SAMPLES_PATH,
    FAILURES_PATH,
    GRID_PATH,
)
FIXED_ARTIFACT_METADATA = {
    EFFECTIVE_CONFIG_PATH: (
        "application/json",
        "semantic-config-schema-v3",
        "effective_config",
    ),
    BEST_CHECKPOINT_PATH: (
        "application/x-pytorch-checkpoint",
        "checkpoint-format-3",
        "best_checkpoint",
    ),
    LAST_CHECKPOINT_PATH: (
        "application/x-pytorch-checkpoint",
        "checkpoint-format-3",
        "last_checkpoint",
    ),
    HISTORY_PATH: (
        "application/json",
        "training-history-schema-v1",
        "training_history",
    ),
    SAMPLES_PATH: (
        "application/json",
        "sample-metrics-schema-v1",
        "sample_metrics",
    ),
    FAILURES_PATH: (
        "application/json",
        FAILURE_SELECTION_VERSION,
        "failure_selection",
    ),
    GRID_PATH: ("image/png", GRID_ALGORITHM_VERSION, "comparison_grid"),
}

LOGICAL_PATHS = {
    "train": "prepared/train",
    "validation": "prepared/validation",
    "test": "prepared/test",
    "play_data": "operational/play-data",
    "play_data_output": "operational/play-data/output",
    "stage_data": "operational/stage-data",
    "models": "artifacts/checkpoints",
    "config": "operational/config",
    "tests": "operational/tests",
    "model_path": "artifacts/checkpoints",
}

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveBytes = Annotated[int, Field(gt=0)]
CpuPeakMethod = Literal[
    "windows-getprocessmemoryinfo-peak-working-set-v1",
    "resource-getrusage-ru_maxrss-bytes-v1",
    "resource-getrusage-ru_maxrss-kib-v1",
]
DEPENDENCY_NAMES = (
    "Python",
    "PyTorch",
    "TorchVision",
    "NumPy",
    "Pillow",
    "image-colorizer-baseline",
)
ArtifactRole = Literal[
    "effective_config",
    "best_checkpoint",
    "last_checkpoint",
    "training_history",
    "sample_metrics",
    "failure_selection",
    "comparison_grid",
]
ContentType = Literal[
    "application/json",
    "application/x-pytorch-checkpoint",
    "image/png",
]
ImportProvenance = Literal[
    "source-checkout",
    "site-packages",
    "stdlib",
    "unknown",
]


def _canonical_relative_path(value: str) -> str:
    candidate = normalize_relative_posix_path(value)
    if candidate != value:
        raise ValueError(f"Path is not canonical relative POSIX form: {value!r}.")
    return candidate


class ArtifactRecord(BaseModel):
    """Hash and semantic role for one fixed bundle artifact."""

    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: Sha256
    byte_size: int = Field(ge=0)
    content_type: ContentType
    schema_or_algorithm_version: NonBlankString
    semantic_role: ArtifactRole

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return _canonical_relative_path(value)


class SourceMetadataIdentity(BaseModel):
    """Path-independent operator-supplied source identity."""

    model_config = ConfigDict(extra="forbid")

    source_name: NonBlankString
    source_version: NonBlankString
    source_reference: NonBlankString
    license: NonBlankString
    license_reference: str | None
    retrieval_date: NonBlankString
    preprocessing_version: NonBlankString


class PreparedDatasetBinding(BaseModel):
    """Exact version-dispatched prepared-dataset identity and assurance."""

    model_config = ConfigDict(extra="forbid")

    manifest_schema_version: Literal[3, 4] = 4
    preparation_algorithm_version: Literal[
        "deterministic-png-split-v2", "deterministic-png-split-v3"
    ] = "deterministic-png-split-v3"
    root_manifest_sha256: Sha256
    canonical_split_hash: Sha256
    dataset_identifier: NonBlankString
    split_identifier: NonBlankString
    source_metadata: SourceMetadataIdentity
    counts: SplitCounts
    assurance_level: Literal["prepared-only", "source-bound"]

    @model_validator(mode="after")
    def validate_canonical_identifiers(self) -> Self:
        expected_dataset = f"prepared-manifest-sha256:{self.root_manifest_sha256}"
        expected_split = f"sha256:{self.canonical_split_hash}"
        if self.dataset_identifier != expected_dataset:
            raise ValueError("Prepared dataset identifier is not canonical for its manifest hash.")
        if self.split_identifier != expected_split:
            raise ValueError("Prepared split identifier is not canonical for its split hash.")
        return self


class DependencyRecord(BaseModel):
    """Version and non-path import provenance for one dependency."""

    model_config = ConfigDict(extra="forbid")

    name: NonBlankString
    version: NonBlankString
    import_provenance: ImportProvenance


class RuntimeProvenance(BaseModel):
    """Execution environment facts that do not define semantic identity."""

    model_config = ConfigDict(extra="forbid")

    python_version: NonBlankString
    platform: NonBlankString
    device_type: Literal["cpu", "cuda"]
    device_name: NonBlankString | None
    dependencies: list[DependencyRecord] = Field(min_length=6, max_length=6)

    @model_validator(mode="after")
    def validate_environment_shape(self) -> Self:
        if self.device_type == "cpu" and self.device_name is not None:
            raise ValueError("CPU runtime provenance requires device_name=null.")
        if self.device_type == "cuda" and self.device_name is None:
            raise ValueError("CUDA runtime provenance requires a nonblank device name.")
        names = tuple(record.name for record in self.dependencies)
        if names != DEPENDENCY_NAMES:
            raise ValueError(
                "Runtime dependencies must use the fixed ordered dependency-name contract."
            )
        if len(set(names)) != len(names):
            raise ValueError("Runtime dependency names must be unique.")
        return self


class RuntimeEvidence(BaseModel):
    """Honest monotonic timing and explicitly scoped memory measurements."""

    model_config = ConfigDict(extra="forbid")

    measurement_version: Literal["perf-counter-tracemalloc-v2"] = "perf-counter-tracemalloc-v2"
    training_elapsed_seconds: float = Field(ge=0.0)
    evaluation_artifact_elapsed_seconds: float = Field(ge=0.0)
    total_elapsed_seconds: float = Field(ge=0.0)
    python_tracemalloc_peak_bytes: int = Field(gt=0)
    cpu_process_peak_bytes: PositiveBytes | None
    cpu_process_peak_method: CpuPeakMethod | None
    cpu_process_peak_unavailable_reason: NonBlankString | None
    cuda_peak_allocated_bytes: PositiveBytes | None
    cuda_peak_reserved_bytes: PositiveBytes | None
    cuda_memory_unavailable_reason: NonBlankString | None

    @model_validator(mode="after")
    def validate_memory_honesty(self) -> Self:
        if self.total_elapsed_seconds < (
            self.training_elapsed_seconds + self.evaluation_artifact_elapsed_seconds
        ):
            raise ValueError(
                "Total elapsed time cannot be below training plus evaluation/artifact time."
            )
        cpu_available = self.cpu_process_peak_bytes is not None
        if cpu_available != (self.cpu_process_peak_method is not None):
            raise ValueError("CPU peak value and measurement method must appear together.")
        if cpu_available == (self.cpu_process_peak_unavailable_reason is not None):
            raise ValueError(
                "CPU peak evidence requires either a value/method or an unavailable reason."
            )
        cuda_available = (
            self.cuda_peak_allocated_bytes is not None and self.cuda_peak_reserved_bytes is not None
        )
        if (self.cuda_peak_allocated_bytes is None) != (self.cuda_peak_reserved_bytes is None):
            raise ValueError("CUDA allocated and reserved peaks must appear together.")
        if cuda_available == (self.cuda_memory_unavailable_reason is not None):
            raise ValueError(
                "CUDA memory evidence requires either both peaks or an unavailable reason."
            )
        return self


class MetricTriple(BaseModel):
    """Weighted loss, PSNR, and SSIM for one prediction family."""

    model_config = ConfigDict(extra="forbid")

    loss: float
    psnr: float
    ssim: float


class AggregateMetrics(BaseModel):
    """Sample-count-weighted aggregate metrics for all prediction families."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int = Field(gt=0)
    model: MetricTriple
    grayscale_replication: MetricTriple
    mean_color: MetricTriple


class SampleMetricRecord(BaseModel):
    """Stable per-sample scientific evidence in canonical source-ID order."""

    model_config = ConfigDict(extra="forbid")

    source_id: NonBlankString
    target_prepared_path: str
    grayscale_prepared_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    model: MetricTriple
    grayscale_replication: MetricTriple
    mean_color: MetricTriple
    rank_model_psnr: float
    rank_model_ssim: float
    rank_source_id: NonBlankString

    @field_validator("target_prepared_path", "grayscale_prepared_path")
    @classmethod
    def validate_paths(cls, value: str) -> str:
        return _canonical_relative_path(value)

    @model_validator(mode="after")
    def validate_rank(self) -> Self:
        if (
            self.rank_model_psnr != self.model.psnr
            or self.rank_model_ssim != self.model.ssim
            or self.rank_source_id != self.source_id
        ):
            raise ValueError("Sample rank values must exactly mirror model metrics and source ID.")
        return self


class SampleMetricsDocument(BaseModel):
    """Canonical per-sample and independently aggregatable metric evidence."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    metric_implementations: dict[str, NonBlankString]
    tolerance: float = Field(default=METRIC_TOLERANCE, ge=METRIC_TOLERANCE, le=METRIC_TOLERANCE)
    samples: list[SampleMetricRecord] = Field(min_length=1)


class HistoryEvidence(BaseModel):
    """Canonical complete training history."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    train_losses: list[float]
    val_losses: list[float]
    train_psnrs: list[float]
    val_psnrs: list[float]
    train_ssims: list[float]
    val_ssims: list[float]


class FailureSelection(BaseModel):
    """Deterministic lowest-model-PSNR failure selection."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    algorithm_version: Literal["lowest-model-psnr-v1"] = "lowest-model-psnr-v1"
    requested_count: int = Field(ge=1)
    selected_source_ids: list[NonBlankString] = Field(min_length=1)


class CheckpointRoleEvidence(BaseModel):
    """Role-specific state read from one validated format-3 checkpoint."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["best", "last"]
    path: str
    sha256: Sha256
    completed_epoch: int = Field(ge=1)
    global_optimizer_step: int = Field(ge=1)
    best_metric_name: Literal["validation_loss"] = "validation_loss"
    best_metric: float
    best_metric_epoch: int = Field(ge=1)
    model_parameter_count: int = Field(gt=0)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return _canonical_relative_path(value)


class _ExperimentPoliciesBase(BaseModel):
    """Fields shared by frozen experiment-policy versions."""

    model_config = ConfigDict(extra="forbid")

    failure_selection_version: Literal["lowest-model-psnr-v1"] = "lowest-model-psnr-v1"
    grid_algorithm_version: Literal["five-panel-failure-grid-v1"] = "five-panel-failure-grid-v1"
    bundle_integrity_version: Literal["canonical-artifact-bundle-sha256-v1"] = (
        "canonical-artifact-bundle-sha256-v1"
    )
    publication_version: Literal["owned-staging-atomic-no-replace-v1"] = (
        "owned-staging-atomic-no-replace-v1"
    )
    runtime_measurement_version: Literal["perf-counter-tracemalloc-v2"] = (
        "perf-counter-tracemalloc-v2"
    )
    failure_count: int = Field(ge=1)
    grid_separator_width: Literal[2] = 2
    grid_separator_rgb: tuple[Literal[255], Literal[0], Literal[255]] = (
        255,
        0,
        255,
    )
    png_compression_level: Literal[9] = 9
    png_optimize: Literal[False] = False
    resume: Literal[False] = False
    source_bound_prepared_validation: bool


class ExperimentPoliciesV2(_ExperimentPoliciesBase):
    """Frozen semantic policy for experiment schema 2."""

    experiment_algorithm_version: Literal["colorizer-experiment-v2"] = "colorizer-experiment-v2"


class ExperimentPoliciesV3(_ExperimentPoliciesBase):
    """Current semantic policy for experiment schema 3."""

    experiment_algorithm_version: Literal["colorizer-experiment-v3"] = "colorizer-experiment-v3"


ExperimentPolicies = Annotated[
    ExperimentPoliciesV2 | ExperimentPoliciesV3,
    Field(discriminator="experiment_algorithm_version"),
]


class EffectiveExperimentConfiguration(BaseModel):
    """Path-independent AppConfig plus experiment policy versions."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2, 3] = 3
    app_config: AppConfig
    policies: ExperimentPolicies

    @model_validator(mode="after")
    def validate_logical_paths(self) -> Self:
        expected_algorithm = f"colorizer-experiment-v{self.schema_version}"
        if self.policies.experiment_algorithm_version != expected_algorithm:
            raise ValueError(
                "Semantic-config schema and experiment policy algorithm versions disagree."
            )
        config = self.app_config
        observed = {
            "train": config.directories.data.train.as_posix(),
            "validation": config.directories.data.val.as_posix(),
            "test": config.directories.data.test.as_posix(),
            "play_data": config.directories.data.play_data.as_posix(),
            "play_data_output": config.directories.data.play_data_output.as_posix(),
            "stage_data": config.directories.data.stage_data.as_posix(),
            "models": config.directories.models.as_posix(),
            "config": config.directories.config.as_posix(),
            "tests": config.directories.tests.as_posix(),
            "model_path": config.model.path.as_posix(),
        }
        if observed != LOGICAL_PATHS:
            raise ValueError(
                "Effective experiment configuration must use the fixed logical path tokens."
            )
        if config.model.file_name != "best.pt":
            raise ValueError("Effective experiment checkpoint filename must be 'best.pt'.")
        return self


class RootExperimentManifest(BaseModel):
    """Canonical root manifest for a complete fixed-layout experiment bundle."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2, 3] = 3
    experiment_algorithm_version: Literal["colorizer-experiment-v2", "colorizer-experiment-v3"] = (
        "colorizer-experiment-v3"
    )
    tool_version: Literal["0.1.0a0"] = "0.1.0a0"
    code_sha: GitSha | None
    semantic_experiment_id: Sha256
    dataset_binding: PreparedDatasetBinding
    effective_config_path: Literal["config/effective-config.json"] = "config/effective-config.json"
    effective_config_sha256: Sha256
    semantic_configuration_hash: Sha256
    primary_selection_metric: Literal["validation_loss"] = "validation_loss"
    metric_implementations: dict[str, NonBlankString]
    baseline_implementations: dict[str, NonBlankString]
    runtime_provenance: RuntimeProvenance
    runtime_evidence: RuntimeEvidence
    model_architecture: NonBlankString
    model_parameter_count: int = Field(gt=0)
    epochs_completed: int = Field(ge=1)
    global_optimizer_step: int = Field(ge=1)
    best_metric_epoch: int = Field(ge=1)
    best_validation_loss: float
    aggregates: AggregateMetrics
    mean_color_rgb: tuple[float, float, float]
    mean_color_training_pixel_count: int = Field(gt=0)
    failure_selection_path: Literal["selections/failures.json"] = "selections/failures.json"
    failure_selection_version: Literal["lowest-model-psnr-v1"] = "lowest-model-psnr-v1"
    requested_failure_count: int = Field(ge=1)
    selected_failure_count: int = Field(ge=1)
    grid_path: Literal["grids/comparison.png"] = "grids/comparison.png"
    grid_algorithm_version: Literal["five-panel-failure-grid-v1"] = "five-panel-failure-grid-v1"
    grid_mode: Literal["RGB"] = "RGB"
    grid_width: int = Field(gt=0)
    grid_height: int = Field(gt=0)
    checkpoints: list[CheckpointRoleEvidence] = Field(min_length=2, max_length=2)
    artifacts: list[ArtifactRecord] = Field(min_length=7, max_length=7)
    bundle_integrity_hash: Sha256

    @model_validator(mode="after")
    def validate_unique_roles_and_paths(self) -> Self:
        expected_algorithm = f"colorizer-experiment-v{self.schema_version}"
        if self.experiment_algorithm_version != expected_algorithm:
            raise ValueError("Experiment schema and algorithm versions disagree.")
        expected_prepared = (
            (3, "deterministic-png-split-v2")
            if self.schema_version == 2
            else (4, "deterministic-png-split-v3")
        )
        observed_prepared = (
            self.dataset_binding.manifest_schema_version,
            self.dataset_binding.preparation_algorithm_version,
        )
        if observed_prepared != expected_prepared:
            raise ValueError(
                f"Experiment schema v{self.schema_version} requires prepared schema "
                f"{expected_prepared[0]} and {expected_prepared[1]}."
            )
        artifact_paths = [record.path for record in self.artifacts]
        if len(set(artifact_paths)) != len(artifact_paths):
            raise ValueError("Artifact paths must be unique.")
        if artifact_paths != list(FIXED_ARTIFACT_PATHS):
            raise ValueError("Artifact records must match the ordered fixed experiment layout.")
        for record in self.artifacts:
            expected = FIXED_ARTIFACT_METADATA[record.path]
            if record.path == EFFECTIVE_CONFIG_PATH and self.schema_version == 2:
                expected = (
                    "application/json",
                    "semantic-config-schema-v2",
                    "effective_config",
                )
            observed = (
                record.content_type,
                record.schema_or_algorithm_version,
                record.semantic_role,
            )
            if observed != expected:
                raise ValueError(f"Artifact metadata is invalid for {record.path!r}.")
        if [record.role for record in self.checkpoints] != ["best", "last"]:
            raise ValueError("Checkpoint evidence must contain ordered best and last roles.")
        expected_selected = min(
            self.requested_failure_count,
            self.aggregates.sample_count,
        )
        if self.selected_failure_count != expected_selected:
            raise ValueError(
                "Selected failure count must equal the requested/sample-count minimum."
            )
        return self


class ExperimentValidationSummary(BaseModel):
    """Machine-readable assurance report for independent validation."""

    model_config = ConfigDict(extra="forbid")

    valid: Literal[True] = True
    schema_version: Literal[2, 3] = 3
    experiment_algorithm_version: Literal["colorizer-experiment-v2", "colorizer-experiment-v3"] = (
        "colorizer-experiment-v3"
    )
    semantic_experiment_id: Sha256
    bundle_integrity_hash: Sha256
    artifacts_verified: int = Field(ge=7)
    checkpoints_verified: bool
    prepared_verified: bool
    source_verified: bool
    selection_verified: bool
    metrics_recomputed: bool
    failure_selection_recomputed: bool
    grid_reconstructed: bool
    runtime_environment_match: bool


class ExperimentRunSummary(BaseModel):
    """Compact JSON-only success output for the experiment CLI."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[3] = 3
    experiment_algorithm_version: Literal["colorizer-experiment-v3"] = "colorizer-experiment-v3"
    semantic_experiment_id: Sha256
    bundle_integrity_hash: Sha256
    source_verified: bool
    selection_verified: bool
    sample_count: int = Field(gt=0)
    selected_failure_count: int = Field(gt=0)


__all__ = [
    "BEST_CHECKPOINT_PATH",
    "BUNDLE_INTEGRITY_VERSION",
    "DEPENDENCY_NAMES",
    "EFFECTIVE_CONFIG_PATH",
    "EXPERIMENT_ALGORITHM_VERSION",
    "EXPERIMENT_MANIFEST_PATH",
    "EXPERIMENT_SCHEMA_VERSION",
    "FAILURES_PATH",
    "FAILURE_SELECTION_VERSION",
    "FIXED_ARTIFACT_METADATA",
    "FIXED_ARTIFACT_PATHS",
    "GRID_ALGORITHM_VERSION",
    "GRID_PATH",
    "GRID_SEPARATOR_RGB",
    "GRID_SEPARATOR_WIDTH",
    "HISTORY_PATH",
    "LAST_CHECKPOINT_PATH",
    "LOGICAL_PATHS",
    "METRIC_TOLERANCE",
    "PUBLICATION_VERSION",
    "RUNTIME_MEASUREMENT_VERSION",
    "SAMPLES_PATH",
    "SEMANTIC_CONFIG_VERSION",
    "TOOL_VERSION",
    "AggregateMetrics",
    "ArtifactRecord",
    "CheckpointRoleEvidence",
    "CpuPeakMethod",
    "DependencyRecord",
    "EffectiveExperimentConfiguration",
    "ExperimentPolicies",
    "ExperimentPoliciesV2",
    "ExperimentPoliciesV3",
    "ExperimentRunSummary",
    "ExperimentValidationSummary",
    "FailureSelection",
    "HistoryEvidence",
    "ImportProvenance",
    "MetricTriple",
    "PreparedDatasetBinding",
    "RootExperimentManifest",
    "RuntimeEvidence",
    "RuntimeProvenance",
    "SampleMetricRecord",
    "SampleMetricsDocument",
    "SourceMetadataIdentity",
]
