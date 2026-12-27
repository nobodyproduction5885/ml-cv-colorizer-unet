"""Independent bundle-only and prepared-bound experiment validation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch
from PIL import Image

from image_colorizer.configuration import AppConfig
from image_colorizer.data_preparation.legacy_v3 import (
    LegacyRootManifestV3,
    LegacyValidationSummaryV1,
    load_legacy_root_manifest,
    validate_legacy_prepared_dataset,
)
from image_colorizer.data_preparation.schemas import RootManifest, ValidationSummary
from image_colorizer.data_preparation.selection_schemas import SourceSelectionManifest
from image_colorizer.data_preparation.validation import validate_prepared_dataset
from image_colorizer.metrics import (
    GRAYSCALE_BASELINE_IMPLEMENTATION,
    MEAN_COLOR_BASELINE_IMPLEMENTATION,
)
from image_colorizer.training import (
    METRIC_IMPLEMENTATIONS,
    read_checkpoint,
    resume_critical_config,
)

from .binding import (
    build_prepared_dataset_binding,
    prepared_bindings_match_except_assurance,
)
from .canonical import (
    ExperimentValidationError,
    bundle_integrity_hash,
    load_canonical_model,
    semantic_experiment_id,
    sha256_file,
)
from .evaluation import (
    aggregate_sample_metrics,
    evaluate_prepared_test,
    select_failures,
)
from .grid import comparison_grid_bytes, expected_grid_dimensions
from .runtime_evidence import (
    current_validation_runtime,
    runtime_environment_matches,
)
from .schemas import (
    BEST_CHECKPOINT_PATH,
    EFFECTIVE_CONFIG_PATH,
    EXPERIMENT_MANIFEST_PATH,
    FAILURES_PATH,
    FIXED_ARTIFACT_PATHS,
    GRID_PATH,
    HISTORY_PATH,
    LAST_CHECKPOINT_PATH,
    METRIC_TOLERANCE,
    SAMPLES_PATH,
    AggregateMetrics,
    CheckpointRoleEvidence,
    EffectiveExperimentConfiguration,
    ExperimentValidationSummary,
    FailureSelection,
    HistoryEvidence,
    MetricTriple,
    RootExperimentManifest,
    SampleMetricsDocument,
)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _assert_close(actual: float, expected: float, label: str) -> None:
    if abs(actual - expected) > METRIC_TOLERANCE:
        raise ExperimentValidationError(
            f"{label} mismatch: {actual} != {expected} within {METRIC_TOLERANCE}."
        )


def _assert_metric_triple(
    actual: MetricTriple,
    expected: MetricTriple,
    label: str,
) -> None:
    _assert_close(actual.loss, expected.loss, f"{label} loss")
    _assert_close(actual.psnr, expected.psnr, f"{label} PSNR")
    _assert_close(actual.ssim, expected.ssim, f"{label} SSIM")


def _assert_aggregates(
    actual: AggregateMetrics,
    expected: AggregateMetrics,
) -> None:
    if actual.sample_count != expected.sample_count:
        raise ExperimentValidationError("Aggregate sample count mismatch.")
    _assert_metric_triple(actual.model, expected.model, "Model aggregate")
    _assert_metric_triple(
        actual.grayscale_replication,
        expected.grayscale_replication,
        "Grayscale aggregate",
    )
    _assert_metric_triple(actual.mean_color, expected.mean_color, "Mean-color aggregate")


def _validate_fixed_files(
    experiment_root: Path,
    *,
    allow_staging_marker: bool,
) -> None:
    if experiment_root.is_symlink() or experiment_root.is_junction():
        raise ExperimentValidationError("Experiment bundle root may not be a symlink or junction.")
    expected = {EXPERIMENT_MANIFEST_PATH, *FIXED_ARTIFACT_PATHS}
    if allow_staging_marker:
        expected.add(".image-colorizer-experiment-staging-owner.json")
    actual: set[str] = set()
    expected_directories = {
        Path(relative).parent.as_posix()
        for relative in expected
        if Path(relative).parent != Path(".")
    }
    for path in experiment_root.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ExperimentValidationError(
                f"Experiment bundles may not contain symlinks or junctions: {path}"
            )
        if path.is_dir():
            relative_directory = path.relative_to(experiment_root).as_posix()
            if relative_directory not in expected_directories:
                raise ExperimentValidationError(
                    f"Experiment bundle contains unexpected directory: {relative_directory}"
                )
        if path.is_file():
            actual.add(path.relative_to(experiment_root).as_posix())
    missing = expected - actual
    unexpected = actual - expected
    if missing:
        raise ExperimentValidationError(
            f"Experiment bundle is missing fixed file(s): {sorted(missing)}"
        )
    if unexpected:
        raise ExperimentValidationError(
            f"Experiment bundle contains unexpected file(s): {sorted(unexpected)}"
        )


def _validate_artifacts(
    experiment_root: Path,
    root: RootExperimentManifest,
) -> None:
    for record in root.artifacts:
        path = experiment_root / record.path
        if not path.is_file():
            raise ExperimentValidationError(f"Artifact is missing: {record.path}")
        if sha256_file(path) != record.sha256:
            raise ExperimentValidationError(f"Artifact SHA-256 mismatch: {record.path}")
        if path.stat().st_size != record.byte_size:
            raise ExperimentValidationError(f"Artifact byte size mismatch: {record.path}")


def _role_record(
    root: RootExperimentManifest,
    role: str,
) -> CheckpointRoleEvidence:
    return next(record for record in root.checkpoints if record.role == role)


def _validate_checkpoint_roles(
    experiment_root: Path,
    root: RootExperimentManifest,
    effective: EffectiveExperimentConfiguration,
    history: HistoryEvidence,
) -> None:
    device = torch.device("cpu")
    expected_scientific_config = resume_critical_config(effective.app_config)
    for role, relative in (
        ("best", BEST_CHECKPOINT_PATH),
        ("last", LAST_CHECKPOINT_PATH),
    ):
        path = experiment_root / relative
        try:
            checkpoint = read_checkpoint(path, device)
        except Exception as exc:
            raise ExperimentValidationError(f"Unable to validate {role} checkpoint: {exc}") from exc
        record = _role_record(root, role)
        expected_role_fields = {
            "role": role,
            "path": relative,
            "sha256": sha256_file(path),
            "completed_epoch": int(checkpoint["completed_epoch"]),
            "global_optimizer_step": int(checkpoint["global_optimizer_step"]),
            "best_metric_name": checkpoint["best_metric_name"],
            "best_metric": float(checkpoint["best_metric"]),
            "best_metric_epoch": int(checkpoint["best_metric_epoch"]),
            "model_parameter_count": int(checkpoint["model_parameter_count"]),
        }
        observed_role_fields = record.model_dump(mode="json")
        for field, expected in expected_role_fields.items():
            actual = observed_role_fields[field]
            if field == "best_metric":
                _assert_close(
                    float(actual),
                    float(expected),
                    f"{role} checkpoint role-record {field}",
                )
            elif actual != expected:
                raise ExperimentValidationError(f"{role} checkpoint role-record {field} disagrees.")
        if record.model_parameter_count != root.model_parameter_count:
            raise ExperimentValidationError(
                f"{role} checkpoint role-record model parameter count disagrees with root."
            )
        if record.best_metric_name != root.primary_selection_metric:
            raise ExperimentValidationError(
                f"{role} checkpoint role-record primary metric disagrees with root."
            )
        if record.best_metric_epoch != root.best_metric_epoch:
            raise ExperimentValidationError(
                f"{role} checkpoint role-record best epoch disagrees with root."
            )
        _assert_close(
            record.best_metric,
            root.best_validation_loss,
            f"{role} checkpoint role-record best metric versus root",
        )
        stored_scientific_config = dict(checkpoint["resume_critical_config"])
        if stored_scientific_config.get("schema_version") == 1:
            stored_scientific_config["schema_version"] = 2
            stored_scientific_config["preprocessing"] = {"resize_policy": "stretch-bilinear-v1"}
        if stored_scientific_config != expected_scientific_config:
            raise ExperimentValidationError(
                f"{role} checkpoint scientific configuration disagrees."
            )
        if checkpoint["code_sha"] != root.code_sha:
            raise ExperimentValidationError(f"{role} checkpoint code SHA disagrees.")
        if (
            checkpoint["dataset_identifier"] != root.dataset_binding.dataset_identifier
            or checkpoint["split_identifier"] != root.dataset_binding.split_identifier
        ):
            raise ExperimentValidationError(
                f"{role} checkpoint prepared-dataset identity disagrees."
            )
        if checkpoint["metric_implementation_identifiers"] != root.metric_implementations:
            raise ExperimentValidationError(f"{role} checkpoint metric identifiers disagree.")
        if int(checkpoint["model_parameter_count"]) != root.model_parameter_count:
            raise ExperimentValidationError(f"{role} checkpoint model parameter count disagrees.")
        if role == "best":
            if int(checkpoint["completed_epoch"]) != int(checkpoint["best_metric_epoch"]):
                raise ExperimentValidationError(
                    "Best checkpoint does not correspond to the selected best epoch."
                )
            checkpoint_history = cast(Mapping[str, list[float]], checkpoint["history"])
            index = int(checkpoint["completed_epoch"]) - 1
            _assert_close(
                checkpoint_history["val_losses"][index],
                float(checkpoint["best_metric"]),
                "Best checkpoint history metric",
            )
        else:
            if int(checkpoint["completed_epoch"]) != root.epochs_completed:
                raise ExperimentValidationError(
                    "Last checkpoint does not represent the final completed epoch."
                )
            if int(checkpoint["global_optimizer_step"]) != root.global_optimizer_step:
                raise ExperimentValidationError(
                    "Last checkpoint optimizer step disagrees with root evidence."
                )
            checkpoint_history = cast(Mapping[str, list[float]], checkpoint["history"])
            expected_history = history.model_dump(
                mode="json",
                exclude={"schema_version"},
            )
            if dict(checkpoint_history) != expected_history:
                raise ExperimentValidationError(
                    "Last checkpoint does not contain the complete recorded history."
                )
    best = _role_record(root, "best")
    if best.best_metric_epoch != root.best_metric_epoch:
        raise ExperimentValidationError("Root best epoch disagrees with best checkpoint.")
    _assert_close(
        best.best_metric,
        root.best_validation_loss,
        "Root best validation loss",
    )


def _validate_grid_metadata(
    experiment_root: Path,
    root: RootExperimentManifest,
    effective: EffectiveExperimentConfiguration,
    selection: FailureSelection,
) -> None:
    expected_size = expected_grid_dimensions(
        selected_count=len(selection.selected_source_ids),
        panel_width=effective.app_config.training.img_width,
        panel_height=effective.app_config.training.img_height,
    )
    if (root.grid_width, root.grid_height) != expected_size:
        raise ExperimentValidationError("Root comparison-grid dimensions disagree.")
    try:
        with Image.open(experiment_root / GRID_PATH) as image:
            image.load()
            if image.format != "PNG" or image.mode != "RGB" or image.size != expected_size:
                raise ExperimentValidationError(
                    "Comparison grid format, mode, or dimensions disagree."
                )
    except OSError as exc:
        raise ExperimentValidationError(f"Unable to decode comparison grid: {exc}") from exc


def _execution_config_from_bundle(
    effective: EffectiveExperimentConfiguration,
    *,
    experiment_root: Path,
    prepared_root: Path,
) -> AppConfig:
    config = effective.app_config.model_copy(deep=True)
    config.directories.data.train = prepared_root / "train"
    config.directories.data.val = prepared_root / "validation"
    config.directories.data.test = prepared_root / "test"
    config.directories.models = experiment_root / "checkpoints"
    config.model.path = experiment_root / "checkpoints"
    config.model.file_name = "best.pt"
    return config


def _assert_samples_recomputed(
    recorded: SampleMetricsDocument,
    recomputed: SampleMetricsDocument,
) -> None:
    if [item.source_id for item in recorded.samples] != [
        item.source_id for item in recomputed.samples
    ]:
        raise ExperimentValidationError(
            "Per-sample source IDs or canonical ordering disagree with prepared test data."
        )
    for actual, expected in zip(
        recorded.samples,
        recomputed.samples,
        strict=True,
    ):
        for field in (
            "target_prepared_path",
            "grayscale_prepared_path",
            "width",
            "height",
            "rank_source_id",
        ):
            if getattr(actual, field) != getattr(expected, field):
                raise ExperimentValidationError(
                    f"Per-sample {field} mismatch for {actual.source_id}."
                )
        _assert_metric_triple(actual.model, expected.model, f"{actual.source_id} model")
        _assert_metric_triple(
            actual.grayscale_replication,
            expected.grayscale_replication,
            f"{actual.source_id} grayscale",
        )
        _assert_metric_triple(
            actual.mean_color,
            expected.mean_color,
            f"{actual.source_id} mean-color",
        )


def _validate_prepared_binding(
    *,
    experiment_root: Path,
    prepared_root: Path,
    source_root: Path | None,
    selection_manifest: SourceSelectionManifest | None,
    selection_manifest_sha256: str | None,
    root: RootExperimentManifest,
    effective: EffectiveExperimentConfiguration,
    recorded_samples: SampleMetricsDocument,
    recorded_selection: FailureSelection,
) -> tuple[bool, bool, bool]:
    prepared_before = _tree_hashes(prepared_root)
    source_before = _tree_hashes(source_root) if source_root is not None else None
    summary: ValidationSummary | LegacyValidationSummaryV1
    prepared_manifest: RootManifest | LegacyRootManifestV3
    try:
        if root.schema_version == 2:
            if selection_manifest is not None or selection_manifest_sha256 is not None:
                raise ExperimentValidationError(
                    "Experiment schema 2 does not support source-selection evidence."
                )
            summary = validate_legacy_prepared_dataset(
                prepared_root,
                source_root=source_root,
            )
            prepared_manifest = load_legacy_root_manifest(prepared_root)
        elif root.schema_version == 3:
            summary = validate_prepared_dataset(
                prepared_root,
                source_root=source_root,
                selection_manifest=selection_manifest,
                selection_manifest_sha256=selection_manifest_sha256,
            )
            prepared_manifest = RootManifest.model_validate_json(
                (prepared_root / "manifest.json").read_bytes()
            )
        else:
            raise ExperimentValidationError(
                f"Unsupported experiment schema version: {root.schema_version}"
            )
    except Exception as exc:
        raise ExperimentValidationError(f"Prepared-bound dataset validation failed: {exc}") from exc
    try:
        prepared_bytes = (prepared_root / "manifest.json").read_bytes()
    except Exception as exc:
        raise ExperimentValidationError(f"Prepared root manifest is invalid: {exc}") from exc
    reconstructed_binding = build_prepared_dataset_binding(
        prepared_manifest,
        prepared_bytes,
        assurance_level=(
            "source-bound"
            if (
                summary.source_verified
                and (
                    root.schema_version == 2
                    or (isinstance(summary, ValidationSummary) and summary.selection_verified)
                )
            )
            else "prepared-only"
        ),
    )
    if not prepared_bindings_match_except_assurance(
        root.dataset_binding,
        reconstructed_binding,
    ):
        raise ExperimentValidationError(
            "Prepared dataset binding disagrees with the authoritative prepared manifest."
        )
    if source_root is not None and not summary.source_verified:
        raise ExperimentValidationError("Requested source-bound validation was not performed.")

    config = _execution_config_from_bundle(
        effective,
        experiment_root=experiment_root,
        prepared_root=prepared_root,
    )
    device_type = root.runtime_provenance.device_type
    if device_type == "cuda" and not torch.cuda.is_available():
        if _tree_hashes(prepared_root) != prepared_before:
            raise ExperimentValidationError("Prepared files changed during experiment validation.")
        if source_root is not None and source_before is not None:
            if _tree_hashes(source_root) != source_before:
                raise ExperimentValidationError(
                    "Source files changed during experiment validation."
                )
        return False, summary.source_verified, summary.selection_verified
    device = torch.device(device_type)
    recomputed_samples, recomputed_aggregates, baseline, panels = evaluate_prepared_test(
        prepared_root=prepared_root,
        config=config,
        best_checkpoint=experiment_root / BEST_CHECKPOINT_PATH,
        device=device,
        metric_implementations=METRIC_IMPLEMENTATIONS.copy(),
        manifest_schema_version=root.dataset_binding.manifest_schema_version,
    )
    _assert_samples_recomputed(recorded_samples, recomputed_samples)
    _assert_aggregates(root.aggregates, recomputed_aggregates)
    if baseline.mean_color is None:
        raise ExperimentValidationError("Recomputed mean-color baseline is unfitted.")
    for index, (actual, expected) in enumerate(
        zip(root.mean_color_rgb, baseline.mean_color.tolist(), strict=True)
    ):
        _assert_close(actual, float(expected), f"Mean-color channel {index}")
    if baseline.pixel_count != root.mean_color_training_pixel_count:
        raise ExperimentValidationError("Mean-color training pixel count mismatch.")
    recomputed_selection = select_failures(
        recomputed_samples.samples,
        root.requested_failure_count,
    )
    if recomputed_selection != recorded_selection:
        raise ExperimentValidationError(
            "Failure selection disagrees with independently recomputed metrics."
        )
    reconstructed_grid = comparison_grid_bytes(
        selection=recomputed_selection,
        panels=panels,
        panel_width=config.training.img_width,
        panel_height=config.training.img_height,
    )
    if reconstructed_grid != (experiment_root / GRID_PATH).read_bytes():
        raise ExperimentValidationError(
            "Comparison grid differs from independent prepared-bound reconstruction."
        )
    if _tree_hashes(prepared_root) != prepared_before:
        raise ExperimentValidationError("Prepared files changed during experiment validation.")
    if source_root is not None and source_before is not None:
        if _tree_hashes(source_root) != source_before:
            raise ExperimentValidationError("Source files changed during experiment validation.")
    return True, summary.source_verified, summary.selection_verified


def validate_experiment_bundle(
    experiment_root: Path,
    *,
    prepared_root: Path | None = None,
    source_root: Path | None = None,
    selection_manifest: SourceSelectionManifest | None = None,
    selection_manifest_sha256: str | None = None,
    allow_staging_marker: bool = False,
) -> ExperimentValidationSummary:
    """Validate a bundle alone or reconstruct it against prepared data."""

    try:
        if not experiment_root.is_dir():
            raise ExperimentValidationError(
                f"Experiment bundle directory does not exist: {experiment_root}"
            )
        if source_root is not None and prepared_root is None:
            raise ExperimentValidationError(
                "Source-bound experiment validation also requires --prepared."
            )
        selection_supplied = (
            selection_manifest is not None,
            selection_manifest_sha256 is not None,
        )
        if any(selection_supplied) and not all(selection_supplied):
            raise ExperimentValidationError(
                "Selection-bound experiment validation requires both the canonical "
                "selection manifest and its SHA-256."
            )
        if any(selection_supplied) and source_root is None:
            raise ExperimentValidationError(
                "Experiment --selection requires --source for source-bound assurance."
            )
        root = load_canonical_model(
            experiment_root / EXPERIMENT_MANIFEST_PATH,
            RootExperimentManifest,
        )
        if root.schema_version == 2 and any(selection_supplied):
            raise ExperimentValidationError(
                "Experiment schema 2 does not support source-selection evidence."
            )
        _validate_fixed_files(
            experiment_root,
            allow_staging_marker=allow_staging_marker,
        )
        _validate_artifacts(experiment_root, root)
        effective = load_canonical_model(
            experiment_root / EFFECTIVE_CONFIG_PATH,
            EffectiveExperimentConfiguration,
        )
        if effective.schema_version != root.schema_version:
            raise ExperimentValidationError("Root and semantic-config schema versions disagree.")
        if effective.policies.experiment_algorithm_version != root.experiment_algorithm_version:
            raise ExperimentValidationError(
                "Root and semantic policy experiment algorithm versions disagree."
            )
        if sha256_file(experiment_root / EFFECTIVE_CONFIG_PATH) != (root.effective_config_sha256):
            raise ExperimentValidationError("Effective-config SHA-256 mismatch.")
        semantic_hash = sha256_file(experiment_root / EFFECTIVE_CONFIG_PATH)
        if semantic_hash != root.semantic_configuration_hash:
            raise ExperimentValidationError("Semantic configuration hash mismatch.")
        if root.model_architecture != effective.app_config.model.architecture:
            raise ExperimentValidationError(
                "Root model architecture disagrees with effective configuration."
            )
        expected_baselines = {
            "grayscale_replication": GRAYSCALE_BASELINE_IMPLEMENTATION,
            "mean_color": MEAN_COLOR_BASELINE_IMPLEMENTATION,
        }
        if root.baseline_implementations != expected_baselines:
            raise ExperimentValidationError("Baseline implementation identifiers disagree.")
        if root.metric_implementations != METRIC_IMPLEMENTATIONS:
            raise ExperimentValidationError("Metric implementation identifiers disagree.")
        source_bound = root.dataset_binding.assurance_level == "source-bound"
        if effective.policies.source_bound_prepared_validation != source_bound:
            raise ExperimentValidationError(
                "Prepared assurance policy disagrees with the dataset binding."
            )
        if root.requested_failure_count != effective.policies.failure_count:
            raise ExperimentValidationError(
                "Root requested failure count disagrees with semantic experiment policy."
            )
        expected_semantic_id = semantic_experiment_id(
            dataset_binding=root.dataset_binding,
            semantic_config_hash=semantic_hash,
            code_sha=root.code_sha,
            model_architecture=root.model_architecture,
            model_parameter_count=root.model_parameter_count,
            metric_implementations=root.metric_implementations,
            baseline_implementations=root.baseline_implementations,
            experiment_schema_version=root.schema_version,
            experiment_algorithm_version=root.experiment_algorithm_version,
        )
        if expected_semantic_id != root.semantic_experiment_id:
            raise ExperimentValidationError("Semantic experiment ID mismatch.")
        expected_bundle_hash = bundle_integrity_hash(root)
        if expected_bundle_hash != root.bundle_integrity_hash:
            raise ExperimentValidationError("Bundle integrity hash mismatch.")
        current_provenance = current_validation_runtime(root.runtime_provenance)
        runtime_match = runtime_environment_matches(
            root.runtime_provenance,
            current_provenance,
        )

        history = load_canonical_model(
            experiment_root / HISTORY_PATH,
            HistoryEvidence,
        )
        recorded_samples = load_canonical_model(
            experiment_root / SAMPLES_PATH,
            SampleMetricsDocument,
        )
        if recorded_samples.samples != sorted(
            recorded_samples.samples,
            key=lambda item: item.source_id,
        ):
            raise ExperimentValidationError("Sample metrics are not in canonical source-ID order.")
        if recorded_samples.metric_implementations != root.metric_implementations:
            raise ExperimentValidationError("Sample metric identifiers disagree.")
        recomputed_from_samples = aggregate_sample_metrics(recorded_samples.samples)
        _assert_aggregates(root.aggregates, recomputed_from_samples)
        recorded_selection = load_canonical_model(
            experiment_root / FAILURES_PATH,
            FailureSelection,
        )
        expected_selected_count = min(
            root.requested_failure_count,
            root.aggregates.sample_count,
        )
        if root.selected_failure_count != expected_selected_count:
            raise ExperimentValidationError(
                "Root selected failure count disagrees with requested/sample-count policy."
            )
        if recorded_selection.requested_count != root.requested_failure_count:
            raise ExperimentValidationError(
                "Failure-selection requested count disagrees with root policy."
            )
        recomputed_selection = select_failures(
            recorded_samples.samples,
            root.requested_failure_count,
        )
        if recorded_selection != recomputed_selection:
            raise ExperimentValidationError(
                "Failure selection disagrees with recorded sample metrics."
            )
        if len(recorded_selection.selected_source_ids) != root.selected_failure_count:
            raise ExperimentValidationError("Root selected failure count disagrees.")
        _validate_grid_metadata(
            experiment_root,
            root,
            effective,
            recorded_selection,
        )
        _validate_checkpoint_roles(
            experiment_root,
            root,
            effective,
            history,
        )

        prepared_verified = prepared_root is not None
        source_verified = False
        selection_verified = False
        reconstruction_completed = False
        if prepared_root is not None:
            (
                reconstruction_completed,
                source_verified,
                selection_verified,
            ) = _validate_prepared_binding(
                experiment_root=experiment_root,
                prepared_root=prepared_root,
                source_root=source_root,
                selection_manifest=selection_manifest,
                selection_manifest_sha256=selection_manifest_sha256,
                root=root,
                effective=effective,
                recorded_samples=recorded_samples,
                recorded_selection=recorded_selection,
            )
        return ExperimentValidationSummary(
            schema_version=root.schema_version,
            experiment_algorithm_version=root.experiment_algorithm_version,
            semantic_experiment_id=root.semantic_experiment_id,
            bundle_integrity_hash=root.bundle_integrity_hash,
            artifacts_verified=len(root.artifacts),
            checkpoints_verified=True,
            prepared_verified=prepared_verified,
            source_verified=source_verified,
            selection_verified=selection_verified,
            metrics_recomputed=reconstruction_completed,
            failure_selection_recomputed=True,
            grid_reconstructed=reconstruction_completed,
            runtime_environment_match=runtime_match,
        )
    except ExperimentValidationError:
        raise
    except Exception as exc:
        raise ExperimentValidationError(f"Experiment validation failed: {exc}") from exc


__all__ = [
    "ExperimentValidationError",
    "validate_experiment_bundle",
]
