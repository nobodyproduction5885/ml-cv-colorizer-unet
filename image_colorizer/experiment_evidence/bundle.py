"""Create, validate, and atomically publish governed experiment bundles."""

from __future__ import annotations

import json
import os
import time
import tracemalloc
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch

from image_colorizer.atomic_publication import (
    cleanup_owned_staging,
    create_owned_staging,
    output_path_lexists,
    publish_staging_no_replace,
)
from image_colorizer.configuration import AppConfig
from image_colorizer.data_preparation.canonical import canonical_json_bytes
from image_colorizer.data_preparation.preparation import resolve_code_sha
from image_colorizer.data_preparation.schemas import (
    RootManifest,
    ValidationSummary,
    normalize_relative_posix_path,
)
from image_colorizer.data_preparation.selection_schemas import SourceSelectionManifest
from image_colorizer.data_preparation.validation import validate_prepared_dataset
from image_colorizer.metrics import (
    GRAYSCALE_BASELINE_IMPLEMENTATION,
    MEAN_COLOR_BASELINE_IMPLEMENTATION,
)
from image_colorizer.runtime import initialize_runtime
from image_colorizer.training import (
    CHECKPOINT_FORMAT_VERSION,
    METRIC_IMPLEMENTATIONS,
    PRIMARY_SELECTION_METRIC,
    TrainingSummary,
    read_checkpoint,
    resume_critical_config,
    train_model,
)

from .binding import build_prepared_dataset_binding
from .canonical import (
    ExperimentEvidenceError,
    bundle_integrity_hash,
    semantic_configuration_hash,
    semantic_experiment_id,
    sha256_file,
    write_canonical_json,
)
from .evaluation import evaluate_prepared_test, select_failures
from .grid import comparison_grid_bytes, expected_grid_dimensions, verify_grid_file
from .runtime_evidence import (
    cpu_process_peak_memory,
    cuda_peak_memory,
    reset_cuda_peak_memory,
    runtime_provenance,
)
from .schemas import (
    BEST_CHECKPOINT_PATH,
    EFFECTIVE_CONFIG_PATH,
    EXPERIMENT_MANIFEST_PATH,
    FAILURES_PATH,
    FIXED_ARTIFACT_METADATA,
    FIXED_ARTIFACT_PATHS,
    GRID_PATH,
    HISTORY_PATH,
    LAST_CHECKPOINT_PATH,
    LOGICAL_PATHS,
    METRIC_TOLERANCE,
    PUBLICATION_VERSION,
    RUNTIME_MEASUREMENT_VERSION,
    SAMPLES_PATH,
    AggregateMetrics,
    ArtifactRecord,
    ArtifactRole,
    CheckpointRoleEvidence,
    ContentType,
    EffectiveExperimentConfiguration,
    ExperimentPoliciesV3,
    ExperimentRunSummary,
    HistoryEvidence,
    PreparedDatasetBinding,
    RootExperimentManifest,
    RuntimeEvidence,
)

STAGING_MARKER = ".image-colorizer-experiment-staging-owner.json"
STAGING_PREFIX = ".image-colorizer-experiment-staging-"
FailureHook = Callable[[str], None]


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _verify_tree_snapshot(
    root: Path,
    expected: Mapping[str, str],
    label: str,
) -> None:
    current = _tree_hashes(root)
    if current != dict(expected):
        raise ExperimentEvidenceError(f"{label} files changed during the experiment.")


def _selection_snapshot(
    *,
    source_root: Path | None,
    selection_path: Path | None,
    selection_manifest: SourceSelectionManifest | None,
    selection_manifest_sha256: str | None,
) -> bytes | None:
    supplied = (
        selection_path is not None,
        selection_manifest is not None,
        selection_manifest_sha256 is not None,
    )
    if not any(supplied):
        return None
    if not all(supplied):
        raise ExperimentEvidenceError(
            "Selection-bound experiment creation requires the selection path, "
            "canonical manifest, and SHA-256 together."
        )
    if source_root is None:
        raise ExperimentEvidenceError(
            "Experiment --selection requires --source for source-bound assurance."
        )
    assert selection_path is not None
    assert selection_manifest is not None
    assert selection_manifest_sha256 is not None
    try:
        raw = selection_path.read_bytes()
    except OSError as exc:
        raise ExperimentEvidenceError(
            f"Selection manifest could not be read: {selection_path}"
        ) from exc
    if raw != canonical_json_bytes(selection_manifest):
        raise ExperimentEvidenceError(
            "Selection manifest bytes disagree with the supplied canonical selection."
        )
    if sha256_file(selection_path) != selection_manifest_sha256:
        raise ExperimentEvidenceError("Selection manifest SHA-256 disagrees with its bytes.")
    return raw


def _verify_selection_snapshot(
    selection_path: Path | None,
    expected: bytes | None,
) -> None:
    if selection_path is None or expected is None:
        return
    try:
        current = selection_path.read_bytes()
    except OSError as exc:
        raise ExperimentEvidenceError(
            "Selection manifest became unreadable during the experiment."
        ) from exc
    if current != expected:
        raise ExperimentEvidenceError("Selection manifest changed during the experiment.")


def _prepared_binding(
    prepared_root: Path,
    source_root: Path | None,
    selection_manifest: SourceSelectionManifest | None,
    selection_manifest_sha256: str | None,
) -> tuple[RootManifest, PreparedDatasetBinding, bytes, ValidationSummary]:
    manifest_path = prepared_root / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = RootManifest.model_validate_json(manifest_bytes)
    except Exception as exc:
        raise ExperimentEvidenceError(
            f"Prepared root manifest is invalid or unsupported: {exc}"
        ) from exc
    if (
        manifest.schema_version != 4
        or manifest.preparation_algorithm_version != "deterministic-png-split-v3"
    ):
        raise ExperimentEvidenceError(
            "Experiment schema v3 requires prepared schema 4 and deterministic-png-split-v3."
        )
    try:
        summary = validate_prepared_dataset(
            prepared_root,
            source_root=source_root,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_manifest_sha256,
        )
    except Exception as exc:
        raise ExperimentEvidenceError(f"Prepared dataset validation failed: {exc}") from exc
    counts = manifest.actual_counts
    if min(counts.train, counts.validation, counts.test) < 1:
        raise ExperimentEvidenceError(
            "Experiment schema v3 requires non-empty train, validation, and test splits."
        )
    binding = build_prepared_dataset_binding(
        manifest,
        manifest_bytes,
        assurance_level=(
            "source-bound"
            if summary.source_verified and summary.selection_verified
            else "prepared-only"
        ),
    )
    return manifest, binding, manifest_bytes, summary


def _validate_experiment_config(
    config: AppConfig,
    binding: PreparedDatasetBinding,
) -> AppConfig:
    execution = config.model_copy(deep=True)
    if execution.runtime.seed is None:
        raise ExperimentEvidenceError(
            "Experiment schema v3 requires an explicit non-null runtime seed."
        )
    if not execution.runtime.deterministic_algorithms:
        raise ExperimentEvidenceError(
            "Experiment schema v3 requires deterministic_algorithms=true."
        )
    if execution.runtime.cudnn_benchmark:
        raise ExperimentEvidenceError("Experiment schema v3 requires cudnn_benchmark=false.")
    try:
        normalized_architecture = normalize_relative_posix_path(execution.model.architecture)
    except ValueError as exc:
        raise ExperimentEvidenceError(
            "Experiment model architecture must be a portable relative POSIX identifier."
        ) from exc
    if normalized_architecture != execution.model.architecture:
        raise ExperimentEvidenceError(
            "Experiment model architecture must already be canonical POSIX form."
        )
    for field, expected in (
        ("identifier", binding.dataset_identifier),
        ("split_identifier", binding.split_identifier),
    ):
        recorded = getattr(execution.dataset, field)
        if recorded is None:
            setattr(execution.dataset, field, expected)
        elif recorded != expected:
            raise ExperimentEvidenceError(
                f"Training config dataset {field}={recorded!r} conflicts with "
                f"prepared evidence {expected!r}."
            )
    return execution


def _execution_config(
    config: AppConfig,
    *,
    prepared_root: Path,
    staging: Path,
) -> AppConfig:
    execution = config.model_copy(deep=True)
    execution.directories.data.train = prepared_root / "train"
    execution.directories.data.val = prepared_root / "validation"
    execution.directories.data.test = prepared_root / "test"
    execution.directories.data.play_data = staging / "operational" / "play-data"
    execution.directories.data.play_data_output = staging / "operational" / "play-data" / "output"
    execution.directories.data.stage_data = staging / "operational" / "stage-data"
    execution.directories.models = staging / "checkpoints"
    execution.directories.config = staging / "operational" / "config"
    execution.directories.tests = staging / "operational" / "tests"
    execution.model.path = staging / "checkpoints"
    execution.model.file_name = "best.pt"
    return execution


def _semantic_config(
    execution: AppConfig,
    *,
    failure_count: int,
    source_bound: bool,
) -> EffectiveExperimentConfiguration:
    semantic = execution.model_copy(deep=True)
    semantic.directories.data.train = Path(LOGICAL_PATHS["train"])
    semantic.directories.data.val = Path(LOGICAL_PATHS["validation"])
    semantic.directories.data.test = Path(LOGICAL_PATHS["test"])
    semantic.directories.data.play_data = Path(LOGICAL_PATHS["play_data"])
    semantic.directories.data.play_data_output = Path(LOGICAL_PATHS["play_data_output"])
    semantic.directories.data.stage_data = Path(LOGICAL_PATHS["stage_data"])
    semantic.directories.models = Path(LOGICAL_PATHS["models"])
    semantic.directories.config = Path(LOGICAL_PATHS["config"])
    semantic.directories.tests = Path(LOGICAL_PATHS["tests"])
    semantic.model.path = Path(LOGICAL_PATHS["model_path"])
    semantic.model.file_name = "best.pt"
    return EffectiveExperimentConfiguration(
        app_config=semantic,
        policies=ExperimentPoliciesV3(
            failure_count=failure_count,
            source_bound_prepared_validation=source_bound,
        ),
    )


def _checkpoint_role(
    checkpoint: Mapping[str, Any],
    *,
    role: str,
    path: str,
    sha256: str,
    summary: TrainingSummary,
    semantic_config: EffectiveExperimentConfiguration,
    code_sha: str | None,
) -> CheckpointRoleEvidence:
    if checkpoint["resume_critical_config"] != resume_critical_config(semantic_config.app_config):
        raise ExperimentEvidenceError(
            f"{role} checkpoint scientific configuration is not semantic config v3."
        )
    if checkpoint["code_sha"] != code_sha:
        raise ExperimentEvidenceError(f"{role} checkpoint code SHA disagrees.")
    if checkpoint["dataset_identifier"] != semantic_config.app_config.dataset.identifier:
        raise ExperimentEvidenceError(f"{role} checkpoint dataset identifier disagrees.")
    if checkpoint["split_identifier"] != semantic_config.app_config.dataset.split_identifier:
        raise ExperimentEvidenceError(f"{role} checkpoint split identifier disagrees.")
    if checkpoint["metric_implementation_identifiers"] != METRIC_IMPLEMENTATIONS:
        raise ExperimentEvidenceError(f"{role} checkpoint metric identifiers disagree.")
    if checkpoint["best_metric_name"] != PRIMARY_SELECTION_METRIC:
        raise ExperimentEvidenceError(f"{role} checkpoint primary metric disagrees.")
    if int(checkpoint["best_metric_epoch"]) != summary.best_metric_epoch:
        raise ExperimentEvidenceError(f"{role} checkpoint best epoch disagrees.")
    if abs(float(checkpoint["best_metric"]) - summary.best_val_loss) > METRIC_TOLERANCE:
        raise ExperimentEvidenceError(f"{role} checkpoint best metric disagrees.")

    history = cast(Mapping[str, list[float]], checkpoint["history"])
    completed_epoch = int(checkpoint["completed_epoch"])
    if role == "best":
        if completed_epoch != int(checkpoint["best_metric_epoch"]):
            raise ExperimentEvidenceError(
                "Best checkpoint completed epoch must equal its selected best epoch."
            )
        if (
            abs(
                float(history["val_losses"][completed_epoch - 1]) - float(checkpoint["best_metric"])
            )
            > METRIC_TOLERANCE
        ):
            raise ExperimentEvidenceError(
                "Best checkpoint history does not contain its selected metric."
            )
    elif role == "last":
        if completed_epoch != summary.epochs_completed:
            raise ExperimentEvidenceError("Last checkpoint final epoch disagrees.")
        if int(checkpoint["global_optimizer_step"]) != summary.global_optimizer_step:
            raise ExperimentEvidenceError("Last checkpoint optimizer step disagrees.")
        if dict(history) != asdict(summary.history):
            raise ExperimentEvidenceError("Last checkpoint history is incomplete.")
    else:
        raise ExperimentEvidenceError(f"Unsupported checkpoint role {role!r}.")
    return CheckpointRoleEvidence(
        role=cast(Any, role),
        path=path,
        sha256=sha256,
        completed_epoch=completed_epoch,
        global_optimizer_step=int(checkpoint["global_optimizer_step"]),
        best_metric_name=checkpoint["best_metric_name"],
        best_metric=float(checkpoint["best_metric"]),
        best_metric_epoch=int(checkpoint["best_metric_epoch"]),
        model_parameter_count=int(checkpoint["model_parameter_count"]),
    )


def _assert_training_summary_metrics(
    summary: TrainingSummary,
    aggregates: AggregateMetrics,
) -> None:
    if summary.test_sample_count != aggregates.sample_count:
        raise ExperimentEvidenceError(
            "Training summary test sample count disagrees with per-sample evaluation."
        )
    for name, actual, expected in (
        ("loss", aggregates.model.loss, summary.test_loss),
        ("PSNR", aggregates.model.psnr, summary.test_psnr),
        ("SSIM", aggregates.model.ssim, summary.test_ssim),
    ):
        if abs(actual - expected) > METRIC_TOLERANCE:
            raise ExperimentEvidenceError(
                f"Per-sample aggregate model {name} disagrees with training summary: "
                f"{actual} != {expected} within {METRIC_TOLERANCE}."
            )


def _artifact_records(staging: Path) -> list[ArtifactRecord]:
    if CHECKPOINT_FORMAT_VERSION != 3:
        raise ExperimentEvidenceError("Experiment schema v3 requires checkpoint format 3.")
    records = []
    for relative in FIXED_ARTIFACT_PATHS:
        path = staging / relative
        content_type, version, role = FIXED_ARTIFACT_METADATA[relative]
        records.append(
            ArtifactRecord(
                path=relative,
                sha256=sha256_file(path),
                byte_size=path.stat().st_size,
                content_type=cast(ContentType, content_type),
                schema_or_algorithm_version=version,
                semantic_role=cast(ArtifactRole, role),
            )
        )
    return records


def run_experiment_bundle(
    *,
    prepared_root: Path,
    source_root: Path | None,
    config: AppConfig,
    output_root: Path,
    failure_count: int,
    selection_path: Path | None = None,
    selection_manifest: SourceSelectionManifest | None = None,
    selection_manifest_sha256: str | None = None,
    device: torch.device | None = None,
    _failure_hook: FailureHook | None = None,
) -> ExperimentRunSummary:
    """Run one new governed experiment and publish a fixed-layout bundle."""

    total_start = time.perf_counter()
    if failure_count < 1:
        raise ExperimentEvidenceError("failure_count must be at least 1.")
    if output_path_lexists(output_root):
        raise ExperimentEvidenceError(
            f"Refusing to use an existing experiment output path: {output_root}"
        )
    selection_snapshot = _selection_snapshot(
        source_root=source_root,
        selection_path=selection_path,
        selection_manifest=selection_manifest,
        selection_manifest_sha256=selection_manifest_sha256,
    )
    prepared_manifest, binding, prepared_manifest_bytes, prepared_validation = _prepared_binding(
        prepared_root,
        source_root,
        selection_manifest,
        selection_manifest_sha256,
    )
    _verify_selection_snapshot(selection_path, selection_snapshot)
    validated_config = _validate_experiment_config(config, binding)
    prepared_snapshot = _tree_hashes(prepared_root)
    source_snapshot = _tree_hashes(source_root) if source_root is not None else None
    owned_staging = create_owned_staging(
        output_root,
        prefix=STAGING_PREFIX,
        marker_name=STAGING_MARKER,
    )
    staging = owned_staging.path
    output_parent = output_root.parent
    try:
        if _failure_hook is not None:
            _failure_hook("staging-created")
        execution = _execution_config(
            validated_config,
            prepared_root=prepared_root,
            staging=staging,
        )
        semantic = _semantic_config(
            execution,
            failure_count=failure_count,
            source_bound=(
                prepared_validation.source_verified and prepared_validation.selection_verified
            ),
        )
        write_canonical_json(staging / EFFECTIVE_CONFIG_PATH, semantic)
        effective_config_sha = sha256_file(staging / EFFECTIVE_CONFIG_PATH)
        semantic_config_hash = semantic_configuration_hash(semantic)
        code_sha = resolve_code_sha()
        active_device = device or initialize_runtime(execution.runtime)
        provenance = runtime_provenance(active_device)

        tracemalloc.start()
        reset_cuda_peak_memory(active_device)
        training_start = time.perf_counter()
        summary = train_model(
            execution,
            active_device,
            resume=False,
            plot=False,
        )
        training_elapsed = time.perf_counter() - training_start
        best_path = staging / BEST_CHECKPOINT_PATH
        generated_last = summary.last_checkpoint
        final_last = staging / LAST_CHECKPOINT_PATH
        if (
            summary.best_checkpoint != best_path
            or not best_path.is_file()
            or not generated_last.is_file()
        ):
            raise ExperimentEvidenceError(
                "Training did not produce both required best and last checkpoints."
            )
        raw_best_hash = sha256_file(best_path)
        raw_last_hash = sha256_file(generated_last)
        if _failure_hook is not None:
            _failure_hook("after-training")

        os.rename(generated_last, final_last)
        if sha256_file(best_path) != raw_best_hash or sha256_file(final_last) != raw_last_hash:
            raise ExperimentEvidenceError(
                "Published checkpoint bytes differ from the exact training outputs."
            )
        best_checkpoint = read_checkpoint(best_path, active_device)
        last_checkpoint = read_checkpoint(final_last, active_device)
        if _failure_hook is not None:
            _failure_hook("after-checkpoints")

        history = HistoryEvidence(**asdict(summary.history))
        write_canonical_json(staging / HISTORY_PATH, history)
        evaluation_start = time.perf_counter()
        samples, aggregates, baseline, panels = evaluate_prepared_test(
            prepared_root=prepared_root,
            config=execution,
            best_checkpoint=best_path,
            device=active_device,
            metric_implementations=METRIC_IMPLEMENTATIONS.copy(),
            manifest_schema_version=prepared_manifest.schema_version,
        )
        _assert_training_summary_metrics(summary, aggregates)
        write_canonical_json(staging / SAMPLES_PATH, samples)
        selection = select_failures(samples.samples, failure_count)
        write_canonical_json(staging / FAILURES_PATH, selection)
        grid_bytes = comparison_grid_bytes(
            selection=selection,
            panels=panels,
            panel_width=execution.training.img_width,
            panel_height=execution.training.img_height,
        )
        grid_path = staging / GRID_PATH
        grid_path.parent.mkdir(parents=True, exist_ok=True)
        grid_path.write_bytes(grid_bytes)
        grid_size = expected_grid_dimensions(
            selected_count=len(selection.selected_source_ids),
            panel_width=execution.training.img_width,
            panel_height=execution.training.img_height,
        )
        verify_grid_file(grid_path, grid_size)
        evaluation_elapsed = time.perf_counter() - evaluation_start

        python_current, python_peak = tracemalloc.get_traced_memory()
        del python_current
        tracemalloc.stop()
        cpu_peak, cpu_method, cpu_reason = cpu_process_peak_memory()
        cuda_allocated, cuda_reserved, cuda_reason = cuda_peak_memory(active_device)
        runtime = RuntimeEvidence(
            training_elapsed_seconds=training_elapsed,
            evaluation_artifact_elapsed_seconds=evaluation_elapsed,
            total_elapsed_seconds=time.perf_counter() - total_start,
            python_tracemalloc_peak_bytes=python_peak,
            cpu_process_peak_bytes=cpu_peak,
            cpu_process_peak_method=cpu_method,
            cpu_process_peak_unavailable_reason=cpu_reason,
            cuda_peak_allocated_bytes=cuda_allocated,
            cuda_peak_reserved_bytes=cuda_reserved,
            cuda_memory_unavailable_reason=cuda_reason,
        )
        baseline_implementations = {
            "grayscale_replication": GRAYSCALE_BASELINE_IMPLEMENTATION,
            "mean_color": MEAN_COLOR_BASELINE_IMPLEMENTATION,
        }
        model_parameter_count = int(best_checkpoint["model_parameter_count"])
        semantic_id = semantic_experiment_id(
            dataset_binding=binding,
            semantic_config_hash=semantic_config_hash,
            code_sha=code_sha,
            model_architecture=execution.model.architecture,
            model_parameter_count=model_parameter_count,
            metric_implementations=METRIC_IMPLEMENTATIONS.copy(),
            baseline_implementations=baseline_implementations,
        )
        checkpoints = [
            _checkpoint_role(
                best_checkpoint,
                role="best",
                path=BEST_CHECKPOINT_PATH,
                sha256=sha256_file(best_path),
                summary=summary,
                semantic_config=semantic,
                code_sha=code_sha,
            ),
            _checkpoint_role(
                last_checkpoint,
                role="last",
                path=LAST_CHECKPOINT_PATH,
                sha256=sha256_file(final_last),
                summary=summary,
                semantic_config=semantic,
                code_sha=code_sha,
            ),
        ]
        artifacts = _artifact_records(staging)
        if baseline.mean_color is None:
            raise ExperimentEvidenceError("Streaming mean-color baseline was not fitted.")
        mean_color = tuple(float(value) for value in baseline.mean_color.tolist())
        if len(mean_color) != 3:
            raise ExperimentEvidenceError("Mean-color baseline state must contain RGB.")
        root = RootExperimentManifest(
            code_sha=code_sha,
            semantic_experiment_id=semantic_id,
            dataset_binding=binding,
            effective_config_sha256=effective_config_sha,
            semantic_configuration_hash=semantic_config_hash,
            metric_implementations=METRIC_IMPLEMENTATIONS.copy(),
            baseline_implementations=baseline_implementations,
            runtime_provenance=provenance,
            runtime_evidence=runtime,
            model_architecture=execution.model.architecture,
            model_parameter_count=model_parameter_count,
            epochs_completed=summary.epochs_completed,
            global_optimizer_step=summary.global_optimizer_step,
            best_metric_epoch=summary.best_metric_epoch,
            best_validation_loss=summary.best_val_loss,
            aggregates=aggregates,
            mean_color_rgb=cast(tuple[float, float, float], mean_color),
            mean_color_training_pixel_count=baseline.pixel_count,
            requested_failure_count=failure_count,
            selected_failure_count=len(selection.selected_source_ids),
            grid_width=grid_size[0],
            grid_height=grid_size[1],
            checkpoints=checkpoints,
            artifacts=artifacts,
            bundle_integrity_hash="0" * 64,
        )
        root.bundle_integrity_hash = bundle_integrity_hash(root)
        write_canonical_json(staging / EXPERIMENT_MANIFEST_PATH, root)
        if _failure_hook is not None:
            _failure_hook("after-manifest")

        from .validation import validate_experiment_bundle

        validate_experiment_bundle(
            staging,
            prepared_root=prepared_root,
            source_root=source_root,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_manifest_sha256,
            allow_staging_marker=True,
        )
        current_manifest_bytes = (prepared_root / "manifest.json").read_bytes()
        if current_manifest_bytes != prepared_manifest_bytes:
            raise ExperimentEvidenceError(
                "Prepared root-manifest bytes changed during the experiment."
            )
        _verify_tree_snapshot(prepared_root, prepared_snapshot, "Prepared dataset")
        if source_root is not None and source_snapshot is not None:
            _verify_tree_snapshot(source_root, source_snapshot, "Source dataset")
        _verify_selection_snapshot(selection_path, selection_snapshot)
        if output_path_lexists(output_root):
            raise ExperimentEvidenceError(
                f"Experiment output destination appeared during execution: {output_root}"
            )
        marker = owned_staging.marker_path
        try:
            marker.unlink()
            publish_staging_no_replace(staging, output_root)
        except OSError:
            if staging.is_dir() and not marker.exists():
                marker.write_text(
                    json.dumps({"owner_token": owned_staging.owner_token}),
                    encoding="utf-8",
                )
            raise
        return ExperimentRunSummary(
            semantic_experiment_id=root.semantic_experiment_id,
            bundle_integrity_hash=root.bundle_integrity_hash,
            source_verified=prepared_validation.source_verified,
            selection_verified=prepared_validation.selection_verified,
            sample_count=aggregates.sample_count,
            selected_failure_count=len(selection.selected_source_ids),
        )
    except Exception as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        cleanup_owned_staging(owned_staging, output_parent)
        if isinstance(exc, ExperimentEvidenceError):
            raise
        raise ExperimentEvidenceError(f"Experiment failed before publication: {exc}") from exc


__all__ = [
    "PUBLICATION_VERSION",
    "RUNTIME_MEASUREMENT_VERSION",
    "STAGING_MARKER",
    "STAGING_PREFIX",
    "run_experiment_bundle",
]
