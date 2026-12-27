"""Generated-only experiment evidence, determinism, and tamper resistance."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from image_colorizer import cli
from image_colorizer.atomic_publication import OwnedStaging
from image_colorizer.data_preparation import prepare_dataset
from image_colorizer.data_preparation.algorithms import (
    near_duplicate_comparison_count,
    near_duplicate_records,
)
from image_colorizer.data_preparation.canonical import (
    canonical_split_hash,
    write_canonical_json,
)
from image_colorizer.data_preparation.legacy_v3 import (
    LegacyNearDuplicateSummaryV1,
    LegacyRootManifestV3,
    LegacySplitManifestV3,
)
from image_colorizer.data_preparation.schemas import (
    RootManifest as PreparedRootManifest,
    SourceMetadata,
    SplitManifest,
    SplitName,
)
from image_colorizer.data_preparation.selection_schemas import SourceSelectionManifest
from image_colorizer.data_preparation.source_selection import (
    create_source_selection,
    load_source_selection,
    write_source_selection,
)
from image_colorizer.experiment_evidence import (
    ExperimentEvidenceError,
    ExperimentValidationError,
    bundle as bundle_module,
    run_experiment_bundle,
    validate_experiment_bundle,
)
from image_colorizer.experiment_evidence.binding import build_prepared_dataset_binding
from image_colorizer.experiment_evidence.canonical import (
    bundle_integrity_hash,
    canonical_json_bytes,
    semantic_configuration_hash,
    semantic_experiment_id,
    sha256_bytes,
    sha256_file,
)
from image_colorizer.experiment_evidence.evaluation import (
    aggregate_sample_metrics,
    select_failures,
)
from image_colorizer.experiment_evidence.schemas import (
    BEST_CHECKPOINT_PATH,
    EFFECTIVE_CONFIG_PATH,
    EXPERIMENT_MANIFEST_PATH,
    FAILURES_PATH,
    FIXED_ARTIFACT_PATHS,
    GRID_PATH,
    HISTORY_PATH,
    LAST_CHECKPOINT_PATH,
    SAMPLES_PATH,
    EffectiveExperimentConfiguration,
    ExperimentRunSummary,
    FailureSelection,
    HistoryEvidence,
    RootExperimentManifest,
    RuntimeEvidence,
    SampleMetricsDocument,
)
from image_colorizer.training import read_checkpoint
from tests.helpers import build_config

runner = CliRunner()


@dataclass(frozen=True)
class GeneratedExperiment:
    root: Path
    source: Path
    prepared: Path
    bundle: Path
    repeated_bundle: Path
    changed_seed_bundle: Path
    config: Any
    source_hashes: dict[str, str]
    prepared_hashes: dict[str, str]


@dataclass(frozen=True)
class GeneratedSelectionBoundExperiment:
    root: Path
    source: Path
    selection_path: Path
    selection_manifest: SourceSelectionManifest
    selection_sha256: str
    prepared: Path
    bundle: Path
    run_summary: ExperimentRunSummary
    config: Any
    source_hashes: dict[str, str]
    selection_bytes: bytes
    prepared_hashes: dict[str, str]


def _pattern_image(index: int, size: tuple[int, int] = (12, 10)) -> Image.Image:
    image = Image.new("RGB", size)
    pixels = image.load()
    assert pixels is not None
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = (
                (index * 37 + x * 17 + y * 3) % 256,
                (index * 53 + x * 7 + y * 19) % 256,
                (index * 71 + x * 13 + y * 11) % 256,
            )
    return image


def _make_prepared(root: Path) -> tuple[Path, Path]:
    source = root / "source"
    source.mkdir(parents=True)
    for index in range(8):
        path = source / f"source_{index:02d}.png"
        _pattern_image(index).save(path, format="PNG", compress_level=6)
    metadata = SourceMetadata.model_validate(
        {
            "source_name": "generated-phase-2b-fixture",
            "source_version": "1",
            "source_reference": "temporary-generated-test-data",
            "license": "CC-BY-4.0",
            "license_reference": None,
            "retrieval_date": "2026-07-27",
            "preprocessing_version": "prepared-rgb-v1",
            "notes": "Generated only in pytest temporary storage.",
            "source_to_group_mapping": {},
        }
    )
    prepared = root / "prepared"
    prepare_dataset(
        source_root=source,
        metadata=metadata,
        output_root=prepared,
        seed=50,
        train_ratio=0.5,
        validation_ratio=0.25,
        test_ratio=0.25,
        near_duplicate_threshold=4,
    )
    return source, prepared


def _make_selection_bound_prepared(
    root: Path,
) -> tuple[Path, Path, Path, SourceSelectionManifest, str]:
    source = root / "selection-source"
    source.mkdir(parents=True)
    for index in range(8):
        _pattern_image(index + 20).save(
            source / f"selected_{index:02d}.png",
            format="PNG",
            compress_level=6,
        )
    selection_path = root / "selection.json"
    write_source_selection(selection_path, create_source_selection(source))
    selection_manifest, selection_sha256 = load_source_selection(selection_path)
    metadata = SourceMetadata.model_validate(
        {
            "source_name": "generated-selection-bound-fixture",
            "source_version": "1",
            "source_reference": "temporary-generated-test-data",
            "license": "CC-BY-4.0",
            "license_reference": None,
            "retrieval_date": "2026-07-29",
            "preprocessing_version": "prepared-rgb-v1",
            "notes": "Generated only in pytest temporary storage.",
            "source_to_group_mapping": {},
        }
    )
    prepared = root / "selection-prepared"
    prepare_dataset(
        source_root=source,
        metadata=metadata,
        output_root=prepared,
        seed=50,
        train_ratio=0.5,
        validation_ratio=0.25,
        test_ratio=0.25,
        near_duplicate_threshold=4,
        selection_manifest=selection_manifest,
        selection_manifest_sha256=selection_sha256,
    )
    return source, selection_path, prepared, selection_manifest, selection_sha256


def _config(root: Path, prepared: Path, *, seed: int = 123) -> Any:
    config = build_config(
        root,
        data_root=prepared,
        model_directory=root / "operator-model-path",
        epochs=1,
        batch_size=2,
        img_height=8,
        img_width=8,
        num_workers=0,
        mixed_precision=False,
    )
    config.dataset.identifier = None
    config.dataset.split_identifier = None
    config.runtime.seed = seed
    config.runtime.preferred_device = "cpu"
    config.runtime.deterministic_algorithms = True
    config.runtime.cudnn_benchmark = False
    return config


def _run_with_fixed_execution_path(
    *,
    root: Path,
    source: Path,
    prepared: Path,
    config: Any,
    output: Path,
    failure_count: int = 2,
    selection_path: Path | None = None,
    selection_manifest: SourceSelectionManifest | None = None,
    selection_manifest_sha256: str | None = None,
) -> ExperimentRunSummary:
    original = bundle_module.create_owned_staging
    staging_path = root / ".fixed-experiment-execution"

    def create_fixed(
        output_root: Path,
        *,
        prefix: str,
        marker_name: str,
    ) -> OwnedStaging:
        assert output_root == output
        staging_path.mkdir()
        owned = OwnedStaging(
            path=staging_path,
            owner_token="generated-test-owner",
            marker_name=marker_name,
            prefix=prefix,
        )
        owned.marker_path.write_text(
            json.dumps({"owner_token": owned.owner_token}),
            encoding="utf-8",
        )
        return owned

    bundle_module.create_owned_staging = create_fixed
    try:
        return run_experiment_bundle(
            prepared_root=prepared,
            source_root=source,
            selection_path=selection_path,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_manifest_sha256,
            config=config,
            output_root=output,
            failure_count=failure_count,
        )
    finally:
        bundle_module.create_owned_staging = original


@pytest.fixture(scope="module")
def generated_selection_experiment(
    tmp_path_factory: pytest.TempPathFactory,
) -> GeneratedSelectionBoundExperiment:
    root = tmp_path_factory.mktemp("selection-bound-experiment")
    (
        source,
        selection_path,
        prepared,
        selection_manifest,
        selection_sha256,
    ) = _make_selection_bound_prepared(root)
    config = _config(root, prepared)
    source_hashes = _tree_hashes(source)
    selection_bytes = selection_path.read_bytes()
    prepared_hashes = _tree_hashes(prepared)
    bundle = root / "selection-bundle"
    run_summary = _run_with_fixed_execution_path(
        root=root,
        source=source,
        prepared=prepared,
        config=config,
        output=bundle,
        selection_path=selection_path,
        selection_manifest=selection_manifest,
        selection_manifest_sha256=selection_sha256,
    )
    return GeneratedSelectionBoundExperiment(
        root=root,
        source=source,
        selection_path=selection_path,
        selection_manifest=selection_manifest,
        selection_sha256=selection_sha256,
        prepared=prepared,
        bundle=bundle,
        run_summary=run_summary,
        config=config,
        source_hashes=source_hashes,
        selection_bytes=selection_bytes,
        prepared_hashes=prepared_hashes,
    )


@pytest.fixture(scope="module")
def generated_experiment(tmp_path_factory: pytest.TempPathFactory) -> GeneratedExperiment:
    root = tmp_path_factory.mktemp("experiment-evidence")
    source, prepared = _make_prepared(root)
    config = _config(root, prepared)
    source_hashes = _tree_hashes(source)
    prepared_hashes = _tree_hashes(prepared)
    bundle = root / "bundle"
    _run_with_fixed_execution_path(
        root=root,
        source=source,
        prepared=prepared,
        config=config,
        output=bundle,
    )
    repeated = root / "bundle-repeated"
    _run_with_fixed_execution_path(
        root=root,
        source=source,
        prepared=prepared,
        config=config,
        output=repeated,
    )
    changed = root / "bundle-seed-changed"
    changed_config = config.model_copy(deep=True)
    changed_config.runtime.seed = 124
    _run_with_fixed_execution_path(
        root=root,
        source=source,
        prepared=prepared,
        config=changed_config,
        output=changed,
    )
    return GeneratedExperiment(
        root,
        source,
        prepared,
        bundle,
        repeated,
        changed,
        config,
        source_hashes,
        prepared_hashes,
    )


def _copy_bundle(
    generated: GeneratedExperiment,
    tmp_path: Path,
    name: str = "bundle",
) -> Path:
    destination = tmp_path / name
    shutil.copytree(generated.bundle, destination)
    return destination


def _root(bundle: Path) -> RootExperimentManifest:
    return RootExperimentManifest.model_validate_json(
        (bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8")
    )


def _write_root(bundle: Path, root: RootExperimentManifest) -> None:
    root.bundle_integrity_hash = bundle_integrity_hash(root)
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, root)


def _write_raw_root_with_integrity(bundle: Path, raw: dict[str, Any]) -> None:
    identity = dict(raw)
    identity.pop("bundle_integrity_hash", None)
    raw["bundle_integrity_hash"] = sha256_bytes(canonical_json_bytes(identity))
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, raw)


def _rehash_artifact(
    bundle: Path,
    root: RootExperimentManifest,
    relative: str,
) -> None:
    record = next(item for item in root.artifacts if item.path == relative)
    path = bundle / relative
    record.sha256 = sha256_file(path)
    record.byte_size = path.stat().st_size
    for checkpoint in root.checkpoints:
        if checkpoint.path == relative:
            checkpoint.sha256 = record.sha256


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _convert_prepared_to_legacy_v3(prepared: Path) -> LegacyRootManifestV3:
    current = PreparedRootManifest.model_validate_json((prepared / "manifest.json").read_bytes())
    splits = cast(
        tuple[SplitName, SplitName, SplitName],
        ("train", "validation", "test"),
    )
    entries = [
        entry
        for split in splits
        for entry in SplitManifest.model_validate_json(
            (prepared / current.split_manifests[split]).read_bytes()
        ).entries
    ]
    for split in splits:
        split_entries = sorted(
            (entry for entry in entries if entry.split == split),
            key=lambda item: item.source_id,
        )
        write_canonical_json(
            prepared / current.split_manifests[split],
            LegacySplitManifestV3(split=split, entries=split_entries),
        )
    legacy = LegacyRootManifestV3(
        source_metadata=current.source_metadata,
        preparation_configuration=current.preparation_configuration,
        seed=current.seed,
        requested_ratios=current.requested_ratios,
        actual_counts=current.actual_counts,
        source_count=current.source_count,
        group_count=current.group_count,
        duplicate_evidence=current.duplicate_evidence,
        near_duplicates=LegacyNearDuplicateSummaryV1(
            threshold=current.preparation_configuration.near_duplicate_threshold,
            source_count=len(entries),
            comparison_count=near_duplicate_comparison_count(len(entries)),
            pairs=near_duplicate_records(
                entries,
                current.preparation_configuration.near_duplicate_threshold,
            ),
        ),
        code_sha=current.code_sha,
        split_manifests=current.split_manifests,
        canonical_split_hash="0" * 64,
    )
    legacy = legacy.model_copy(
        update={"canonical_split_hash": canonical_split_hash(legacy, entries)}
    )
    write_canonical_json(prepared / "manifest.json", legacy)
    return legacy


def _convert_bundle_to_legacy_v2(
    generated: GeneratedExperiment,
    bundle: Path,
    *,
    legacy_prepared: Path | None = None,
) -> str:
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    effective_raw = json.loads((bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8"))
    effective_raw["schema_version"] = 2
    effective_raw["policies"]["experiment_algorithm_version"] = "colorizer-experiment-v2"
    effective_raw["app_config"].pop("preprocessing")

    if legacy_prepared is None:
        legacy_binding = _root(generated.bundle).dataset_binding.model_copy(
            update={
                "manifest_schema_version": 3,
                "preparation_algorithm_version": "deterministic-png-split-v2",
            }
        )
    else:
        legacy_manifest = LegacyRootManifestV3.model_validate_json(
            (legacy_prepared / "manifest.json").read_bytes()
        )
        legacy_binding = build_prepared_dataset_binding(
            legacy_manifest,
            (legacy_prepared / "manifest.json").read_bytes(),
            assurance_level="source-bound",
        )
    effective_raw["policies"]["source_bound_prepared_validation"] = (
        legacy_binding.assurance_level == "source-bound"
    )
    effective_raw["app_config"]["dataset"] = {
        "identifier": legacy_binding.dataset_identifier,
        "split_identifier": legacy_binding.split_identifier,
    }
    write_canonical_json(bundle / EFFECTIVE_CONFIG_PATH, effective_raw)
    frozen_semantic_hash = sha256_file(bundle / EFFECTIVE_CONFIG_PATH)

    for relative in (BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH):
        checkpoint = read_checkpoint(bundle / relative, torch.device("cpu"))
        checkpoint["effective_config"].pop("preprocessing")
        checkpoint["effective_config"]["dataset"] = {
            "identifier": legacy_binding.dataset_identifier,
            "split_identifier": legacy_binding.split_identifier,
        }
        checkpoint["resume_critical_config"]["schema_version"] = 1
        checkpoint["resume_critical_config"].pop("preprocessing")
        checkpoint["resume_critical_config"]["dataset"] = {
            "identifier": legacy_binding.dataset_identifier,
            "split_identifier": legacy_binding.split_identifier,
        }
        checkpoint["dataset_identifier"] = legacy_binding.dataset_identifier
        checkpoint["split_identifier"] = legacy_binding.split_identifier
        torch.save(checkpoint, bundle / relative)

    raw["schema_version"] = 2
    raw["experiment_algorithm_version"] = "colorizer-experiment-v2"
    raw["dataset_binding"] = legacy_binding.model_dump(mode="json")
    raw["effective_config_sha256"] = frozen_semantic_hash
    raw["semantic_configuration_hash"] = frozen_semantic_hash
    for artifact in raw["artifacts"]:
        path = bundle / artifact["path"]
        artifact["sha256"] = sha256_file(path)
        artifact["byte_size"] = path.stat().st_size
        if artifact["path"] == EFFECTIVE_CONFIG_PATH:
            artifact["schema_or_algorithm_version"] = "semantic-config-schema-v2"
    for checkpoint_record in raw["checkpoints"]:
        checkpoint_record["sha256"] = sha256_file(bundle / checkpoint_record["path"])
    raw["semantic_experiment_id"] = semantic_experiment_id(
        dataset_binding=legacy_binding,
        semantic_config_hash=frozen_semantic_hash,
        code_sha=raw["code_sha"],
        model_architecture=raw["model_architecture"],
        model_parameter_count=raw["model_parameter_count"],
        metric_implementations=raw["metric_implementations"],
        baseline_implementations=raw["baseline_implementations"],
        experiment_schema_version=2,
        experiment_algorithm_version="colorizer-experiment-v2",
    )
    _write_raw_root_with_integrity(bundle, raw)
    return frozen_semantic_hash


def test_bundle_only_and_prepared_bound_validation_assurances(
    generated_experiment: GeneratedExperiment,
) -> None:
    bundle_only = validate_experiment_bundle(generated_experiment.bundle)
    assert bundle_only.prepared_verified is False
    assert bundle_only.source_verified is False
    assert bundle_only.selection_verified is False
    assert bundle_only.metrics_recomputed is False
    assert bundle_only.grid_reconstructed is False
    assert bundle_only.checkpoints_verified is True
    assert bundle_only.failure_selection_recomputed is True
    assert bundle_only.runtime_environment_match is True

    prepared = validate_experiment_bundle(
        generated_experiment.bundle,
        prepared_root=generated_experiment.prepared,
        source_root=generated_experiment.source,
    )
    assert prepared.prepared_verified is True
    assert prepared.source_verified is True
    assert prepared.selection_verified is False
    assert prepared.metrics_recomputed is True
    assert prepared.grid_reconstructed is True
    assert prepared.runtime_environment_match is True


def test_generated_selection_bound_experiment_creation_and_validation(
    generated_selection_experiment: GeneratedSelectionBoundExperiment,
) -> None:
    generated = generated_selection_experiment
    root = _root(generated.bundle)
    effective = EffectiveExperimentConfiguration.model_validate_json(
        (generated.bundle / EFFECTIVE_CONFIG_PATH).read_bytes()
    )
    assert generated.run_summary.source_verified is True
    assert generated.run_summary.selection_verified is True
    assert root.dataset_binding.assurance_level == "source-bound"
    assert effective.policies.source_bound_prepared_validation is True

    bundle_only = validate_experiment_bundle(generated.bundle)
    assert bundle_only.prepared_verified is False
    assert bundle_only.source_verified is False
    assert bundle_only.selection_verified is False
    assert bundle_only.metrics_recomputed is False
    assert bundle_only.grid_reconstructed is False

    prepared_only = validate_experiment_bundle(
        generated.bundle,
        prepared_root=generated.prepared,
    )
    assert prepared_only.prepared_verified is True
    assert prepared_only.source_verified is False
    assert prepared_only.selection_verified is False
    assert prepared_only.metrics_recomputed is True
    assert prepared_only.grid_reconstructed is True

    source_selection_bound = validate_experiment_bundle(
        generated.bundle,
        prepared_root=generated.prepared,
        source_root=generated.source,
        selection_manifest=generated.selection_manifest,
        selection_manifest_sha256=generated.selection_sha256,
    )
    assert source_selection_bound.prepared_verified is True
    assert source_selection_bound.source_verified is True
    assert source_selection_bound.selection_verified is True
    assert source_selection_bound.metrics_recomputed is True
    assert source_selection_bound.grid_reconstructed is True
    assert _tree_hashes(generated.source) == generated.source_hashes
    assert generated.selection_path.read_bytes() == generated.selection_bytes
    assert _tree_hashes(generated.prepared) == generated.prepared_hashes


def test_selection_bound_experiment_argument_and_tamper_rejections(
    generated_selection_experiment: GeneratedSelectionBoundExperiment,
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    generated = generated_selection_experiment
    with pytest.raises(
        ExperimentEvidenceError,
        match=r"selection-bound.*--selection evidence is required",
    ):
        run_experiment_bundle(
            prepared_root=generated.prepared,
            source_root=generated.source,
            config=generated.config,
            output_root=tmp_path / "missing-selection",
            failure_count=2,
        )
    with pytest.raises(ExperimentEvidenceError, match="--selection requires --source"):
        run_experiment_bundle(
            prepared_root=generated.prepared,
            source_root=None,
            selection_path=generated.selection_path,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256=generated.selection_sha256,
            config=generated.config,
            output_root=tmp_path / "selection-without-source",
            failure_count=2,
        )
    with pytest.raises(
        ExperimentValidationError,
        match=r"selection-bound.*--selection evidence is required",
    ):
        validate_experiment_bundle(
            generated.bundle,
            prepared_root=generated.prepared,
            source_root=generated.source,
        )
    with pytest.raises(ExperimentValidationError, match="--selection requires --source"):
        validate_experiment_bundle(
            generated.bundle,
            prepared_root=generated.prepared,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256=generated.selection_sha256,
        )
    with pytest.raises(ExperimentValidationError, match="SHA-256 disagrees"):
        validate_experiment_bundle(
            generated.bundle,
            prepared_root=generated.prepared,
            source_root=generated.source,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256="0" * 64,
        )
    with pytest.raises(
        ExperimentValidationError,
        match="Selection evidence was supplied for unbound prepared data",
    ):
        validate_experiment_bundle(
            generated_experiment.bundle,
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256=generated.selection_sha256,
        )

    changed_selection = tmp_path / "changed-selection.json"
    changed_selection.write_bytes(generated.selection_bytes + b" ")
    with pytest.raises(ExperimentEvidenceError, match="bytes disagree"):
        run_experiment_bundle(
            prepared_root=generated.prepared,
            source_root=generated.source,
            selection_path=changed_selection,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256=generated.selection_sha256,
            config=generated.config,
            output_root=tmp_path / "changed-selection-output",
            failure_count=2,
        )


def test_wrong_tree_and_source_drift_reject_selection_bound_validation(
    generated_selection_experiment: GeneratedSelectionBoundExperiment,
    tmp_path: Path,
) -> None:
    generated = generated_selection_experiment
    other_source = tmp_path / "other-source"
    other_source.mkdir()
    for index in range(8):
        _pattern_image(index + 80).save(other_source / f"other_{index:02d}.png")
    other_selection_path = tmp_path / "other-selection.json"
    write_source_selection(other_selection_path, create_source_selection(other_source))
    other_selection, other_sha = load_source_selection(other_selection_path)
    with pytest.raises(ExperimentValidationError, match="SHA-256 disagrees"):
        validate_experiment_bundle(
            generated.bundle,
            prepared_root=generated.prepared,
            source_root=generated.source,
            selection_manifest=other_selection,
            selection_manifest_sha256=other_sha,
        )

    drifted_source = tmp_path / "drifted-source"
    shutil.copytree(generated.source, drifted_source)
    _pattern_image(999).save(next(drifted_source.glob("*.png")))
    with pytest.raises(
        ExperimentValidationError,
        match="Source selection validation failed",
    ):
        validate_experiment_bundle(
            generated.bundle,
            prepared_root=generated.prepared,
            source_root=drifted_source,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256=generated.selection_sha256,
        )


def test_selection_immutability_preserves_all_inputs_after_failure(
    generated_selection_experiment: GeneratedSelectionBoundExperiment,
    tmp_path: Path,
) -> None:
    generated = generated_selection_experiment
    output = tmp_path / "failed-publication"

    def fail_after_manifest(stage: str) -> None:
        if stage == "after-manifest":
            raise RuntimeError("injected publication failure")

    with pytest.raises(ExperimentEvidenceError, match="injected publication failure"):
        run_experiment_bundle(
            prepared_root=generated.prepared,
            source_root=generated.source,
            selection_path=generated.selection_path,
            selection_manifest=generated.selection_manifest,
            selection_manifest_sha256=generated.selection_sha256,
            config=generated.config,
            output_root=output,
            failure_count=2,
            _failure_hook=fail_after_manifest,
        )
    assert not output.exists()
    assert _tree_hashes(generated.source) == generated.source_hashes
    assert generated.selection_path.read_bytes() == generated.selection_bytes
    assert _tree_hashes(generated.prepared) == generated.prepared_hashes


def test_runtime_environment_dependency_version_drift_is_reported_not_hidden(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    root = _root(bundle)
    root.runtime_provenance.dependencies[1].version = "0.0-runtime-drift"
    _write_root(bundle, root)
    summary = validate_experiment_bundle(bundle)
    assert summary.valid is True
    assert summary.runtime_environment_match is False


@pytest.mark.parametrize("tamper", ["order", "duplicate"])
def test_runtime_provenance_dependency_order_and_uniqueness_are_strict(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    tamper: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    dependencies = raw["runtime_provenance"]["dependencies"]
    if tamper == "order":
        dependencies[0], dependencies[1] = dependencies[1], dependencies[0]
    else:
        dependencies[1]["name"] = dependencies[0]["name"]
    _write_raw_root_with_integrity(bundle, raw)
    with pytest.raises(
        ExperimentValidationError,
        match="fixed ordered dependency-name contract",
    ):
        validate_experiment_bundle(bundle)


@pytest.mark.parametrize(
    ("device_type", "device_name"),
    [("cpu", "fake-cpu-name"), ("cuda", None)],
)
def test_runtime_provenance_device_name_consistency_is_strict(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    device_type: str,
    device_name: str | None,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw["runtime_provenance"]["device_type"] = device_type
    raw["runtime_provenance"]["device_name"] = device_name
    _write_raw_root_with_integrity(bundle, raw)
    with pytest.raises(ExperimentValidationError, match="runtime provenance requires"):
        validate_experiment_bundle(bundle)


@pytest.mark.parametrize("measurement", ["cpu", "cuda"])
def test_zero_runtime_memory_evidence_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    measurement: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    runtime = raw["runtime_evidence"]
    if measurement == "cpu":
        runtime["cpu_process_peak_bytes"] = 0
    else:
        runtime["cuda_peak_allocated_bytes"] = 0
        runtime["cuda_peak_reserved_bytes"] = 0
        runtime["cuda_memory_unavailable_reason"] = None
    _write_raw_root_with_integrity(bundle, raw)
    with pytest.raises(ExperimentValidationError, match="greater than 0"):
        validate_experiment_bundle(bundle)


def test_null_plus_reason_runtime_memory_evidence_is_valid() -> None:
    evidence = RuntimeEvidence(
        training_elapsed_seconds=1.0,
        evaluation_artifact_elapsed_seconds=1.0,
        total_elapsed_seconds=2.0,
        python_tracemalloc_peak_bytes=1,
        cpu_process_peak_bytes=None,
        cpu_process_peak_method=None,
        cpu_process_peak_unavailable_reason="Process peak API unavailable.",
        cuda_peak_allocated_bytes=None,
        cuda_peak_reserved_bytes=None,
        cuda_memory_unavailable_reason="CUDA was not active.",
    )
    assert evidence.cpu_process_peak_bytes is None
    assert evidence.cuda_peak_allocated_bytes is None


def test_fixed_bundle_layout_and_canonical_paths(
    generated_experiment: GeneratedExperiment,
) -> None:
    files = {
        path.relative_to(generated_experiment.bundle).as_posix()
        for path in generated_experiment.bundle.rglob("*")
        if path.is_file()
    }
    assert files == {EXPERIMENT_MANIFEST_PATH, *FIXED_ARTIFACT_PATHS}
    root = _root(generated_experiment.bundle)
    assert {item.path for item in root.artifacts} == set(FIXED_ARTIFACT_PATHS)
    assert root.schema_version == 3
    assert root.experiment_algorithm_version == "colorizer-experiment-v3"
    effective = EffectiveExperimentConfiguration.model_validate_json(
        (generated_experiment.bundle / EFFECTIVE_CONFIG_PATH).read_bytes()
    )
    assert effective.schema_version == 3
    assert effective.policies.experiment_algorithm_version == "colorizer-experiment-v3"


def test_generated_legacy_schema_v2_bundle_remains_read_only_valid(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path, "legacy-v2")
    frozen_semantic_hash = _convert_bundle_to_legacy_v2(generated_experiment, bundle)

    summary = validate_experiment_bundle(bundle)

    assert summary.schema_version == 2
    assert summary.experiment_algorithm_version == "colorizer-experiment-v2"
    legacy_effective = EffectiveExperimentConfiguration.model_validate_json(
        (bundle / EFFECTIVE_CONFIG_PATH).read_bytes()
    )
    assert legacy_effective.policies.experiment_algorithm_version == "colorizer-experiment-v2"
    assert sha256_file(bundle / EFFECTIVE_CONFIG_PATH) == frozen_semantic_hash
    assert (
        _root(bundle).dataset_binding.preparation_algorithm_version == "deterministic-png-split-v2"
    )


def test_generated_legacy_schema_v2_prepared_and_source_bound_validation(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    prepared = tmp_path / "legacy-prepared-v3"
    shutil.copytree(generated_experiment.prepared, prepared)
    legacy_manifest = _convert_prepared_to_legacy_v3(prepared)
    bundle = _copy_bundle(generated_experiment, tmp_path, "legacy-v2-prepared-bound")
    _convert_bundle_to_legacy_v2(
        generated_experiment,
        bundle,
        legacy_prepared=prepared,
    )
    frozen_config_bytes = (bundle / EFFECTIVE_CONFIG_PATH).read_bytes()
    frozen_semantic_id = _root(bundle).semantic_experiment_id

    bundle_only = validate_experiment_bundle(bundle)
    prepared_only = validate_experiment_bundle(bundle, prepared_root=prepared)
    source_bound = validate_experiment_bundle(
        bundle,
        prepared_root=prepared,
        source_root=generated_experiment.source,
    )

    assert legacy_manifest.schema_version == 3
    assert bundle_only.prepared_verified is False
    assert bundle_only.selection_verified is False
    assert prepared_only.prepared_verified is True
    assert prepared_only.source_verified is False
    assert prepared_only.selection_verified is False
    assert prepared_only.metrics_recomputed is True
    assert prepared_only.grid_reconstructed is True
    assert source_bound.prepared_verified is True
    assert source_bound.source_verified is True
    assert source_bound.selection_verified is False
    assert source_bound.metrics_recomputed is True
    assert source_bound.grid_reconstructed is True
    assert (bundle / EFFECTIVE_CONFIG_PATH).read_bytes() == frozen_config_bytes
    assert _root(bundle).semantic_experiment_id == frozen_semantic_id
    assert frozen_semantic_id != _root(generated_experiment.bundle).semantic_experiment_id


def test_schema2_rejects_source_selection_evidence(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    prepared = tmp_path / "legacy-prepared-with-selection-argument"
    shutil.copytree(generated_experiment.prepared, prepared)
    _convert_prepared_to_legacy_v3(prepared)
    bundle = _copy_bundle(generated_experiment, tmp_path, "legacy-selection-rejected")
    _convert_bundle_to_legacy_v2(
        generated_experiment,
        bundle,
        legacy_prepared=prepared,
    )
    selection_path = tmp_path / "legacy-unsupported-selection.json"
    write_source_selection(
        selection_path,
        create_source_selection(generated_experiment.source),
    )
    selection, selection_sha = load_source_selection(selection_path)

    with pytest.raises(
        ExperimentValidationError,
        match="schema 2 does not support source-selection evidence",
    ):
        validate_experiment_bundle(
            bundle,
            prepared_root=prepared,
            source_root=generated_experiment.source,
            selection_manifest=selection,
            selection_manifest_sha256=selection_sha,
        )


def test_schema2_rejects_current_schema4_prepared_evidence(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path, "legacy-v2-current-prepared")
    _convert_bundle_to_legacy_v2(generated_experiment, bundle)

    with pytest.raises(
        ExperimentValidationError,
        match=r"Prepared-bound dataset validation failed.*legacy manifest schema version 4",
    ):
        validate_experiment_bundle(
            bundle,
            prepared_root=generated_experiment.prepared,
        )


def test_schema3_rejects_legacy_schema3_prepared_evidence(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    prepared = tmp_path / "legacy-v3-with-current-bundle"
    shutil.copytree(generated_experiment.prepared, prepared)
    _convert_prepared_to_legacy_v3(prepared)

    with pytest.raises(
        ExperimentValidationError,
        match=r"Prepared-bound dataset validation failed.*expected 4",
    ):
        validate_experiment_bundle(
            generated_experiment.bundle,
            prepared_root=prepared,
        )


def test_semantic_config_excludes_absolute_operational_paths(
    generated_experiment: GeneratedExperiment,
) -> None:
    config_bytes = (generated_experiment.bundle / EFFECTIVE_CONFIG_PATH).read_bytes()
    assert str(generated_experiment.root).encode() not in config_bytes
    effective = EffectiveExperimentConfiguration.model_validate_json(config_bytes)
    assert effective.app_config.model.path.as_posix() == "artifacts/checkpoints"
    assert effective.app_config.directories.data.train.as_posix() == "prepared/train"


def test_resize_policy_changes_semantic_configuration_hash(
    generated_experiment: GeneratedExperiment,
) -> None:
    config_bytes = (generated_experiment.bundle / EFFECTIVE_CONFIG_PATH).read_bytes()
    effective = EffectiveExperimentConfiguration.model_validate_json(config_bytes)
    changed = effective.model_copy(deep=True)
    changed.app_config.preprocessing.resize_policy = "aspect-fill-center-crop-v1"
    assert semantic_configuration_hash(changed) != semantic_configuration_hash(effective)


def test_schema3_rejects_coordinated_v2_semantic_policy_tamper(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    effective_raw = json.loads((bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8"))
    effective_raw["policies"]["experiment_algorithm_version"] = "colorizer-experiment-v2"
    write_canonical_json(bundle / EFFECTIVE_CONFIG_PATH, effective_raw)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    semantic_hash = sha256_file(bundle / EFFECTIVE_CONFIG_PATH)
    raw["effective_config_sha256"] = semantic_hash
    raw["semantic_configuration_hash"] = semantic_hash
    effective_artifact = next(
        item for item in raw["artifacts"] if item["path"] == EFFECTIVE_CONFIG_PATH
    )
    effective_artifact["sha256"] = semantic_hash
    effective_artifact["byte_size"] = (bundle / EFFECTIVE_CONFIG_PATH).stat().st_size
    raw["semantic_experiment_id"] = semantic_experiment_id(
        dataset_binding=_root(generated_experiment.bundle).dataset_binding,
        semantic_config_hash=semantic_hash,
        code_sha=raw["code_sha"],
        model_architecture=raw["model_architecture"],
        model_parameter_count=raw["model_parameter_count"],
        metric_implementations=raw["metric_implementations"],
        baseline_implementations=raw["baseline_implementations"],
        experiment_schema_version=3,
        experiment_algorithm_version="colorizer-experiment-v3",
    )
    _write_raw_root_with_integrity(bundle, raw)

    with pytest.raises(
        ExperimentValidationError,
        match="Semantic-config schema and experiment policy algorithm versions disagree",
    ):
        validate_experiment_bundle(bundle)


def test_schema2_rejects_v3_semantic_policy(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path, "legacy-v2-policy-v3")
    _convert_bundle_to_legacy_v2(generated_experiment, bundle)
    effective_raw = json.loads((bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8"))
    effective_raw["policies"]["experiment_algorithm_version"] = "colorizer-experiment-v3"
    write_canonical_json(bundle / EFFECTIVE_CONFIG_PATH, effective_raw)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    effective_hash = sha256_file(bundle / EFFECTIVE_CONFIG_PATH)
    raw["effective_config_sha256"] = effective_hash
    raw["semantic_configuration_hash"] = effective_hash
    effective_record = next(
        item for item in raw["artifacts"] if item["path"] == EFFECTIVE_CONFIG_PATH
    )
    effective_record["sha256"] = effective_hash
    effective_record["byte_size"] = (bundle / EFFECTIVE_CONFIG_PATH).stat().st_size
    _write_raw_root_with_integrity(bundle, raw)

    with pytest.raises(
        ExperimentValidationError,
        match="Semantic-config schema and experiment policy algorithm versions disagree",
    ):
        validate_experiment_bundle(bundle)


def test_noncanonical_model_architecture_is_rejected_before_staging(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    config = generated_experiment.config.model_copy(deep=True)
    config.model.architecture = "C:\\operator\\model.py"
    with pytest.raises(ExperimentEvidenceError, match="portable relative POSIX"):
        run_experiment_bundle(
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            config=config,
            output_root=tmp_path / "must-not-exist",
            failure_count=2,
        )
    assert not list(tmp_path.glob(".image-colorizer-experiment-staging-*"))


def test_deterministic_repeated_experiment_artifacts_and_semantic_identity(
    generated_experiment: GeneratedExperiment,
) -> None:
    second = generated_experiment.repeated_bundle
    first_root = _root(generated_experiment.bundle)
    second_root = _root(second)
    assert first_root.semantic_experiment_id == second_root.semantic_experiment_id
    for relative in FIXED_ARTIFACT_PATHS:
        assert (generated_experiment.bundle / relative).read_bytes() == (
            second / relative
        ).read_bytes()
    assert first_root.runtime_evidence != second_root.runtime_evidence
    assert first_root.bundle_integrity_hash != second_root.bundle_integrity_hash
    validate_experiment_bundle(
        second,
        prepared_root=generated_experiment.prepared,
        source_root=generated_experiment.source,
    )


def test_changed_seed_changes_semantic_identity(
    generated_experiment: GeneratedExperiment,
) -> None:
    changed = generated_experiment.changed_seed_bundle
    assert (
        _root(changed).semantic_experiment_id
        != _root(generated_experiment.bundle).semantic_experiment_id
    )


@pytest.mark.parametrize("existing_type", ["empty-directory", "nonempty-directory", "file"])
def test_publication_rejects_and_preserves_existing_output(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    existing_type: str,
) -> None:
    output = tmp_path / "existing"
    if existing_type in {"empty-directory", "nonempty-directory"}:
        output.mkdir()
        if existing_type == "nonempty-directory":
            (output / "caller.txt").write_text("caller-owned", encoding="utf-8")
    else:
        output.write_text("caller-owned", encoding="utf-8")
    with pytest.raises(ExperimentEvidenceError, match="existing experiment output"):
        run_experiment_bundle(
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            config=generated_experiment.config,
            output_root=output,
            failure_count=2,
        )
    if existing_type == "empty-directory":
        assert output.is_dir() and not list(output.iterdir())
    elif existing_type == "nonempty-directory":
        assert (output / "caller.txt").read_text(encoding="utf-8") == "caller-owned"
    else:
        assert output.read_text(encoding="utf-8") == "caller-owned"


@pytest.mark.parametrize("broken", [False, True])
def test_publication_rejects_output_symlinks_when_supported(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    broken: bool,
) -> None:
    target = tmp_path / "missing-target" if broken else tmp_path / "target"
    if not broken:
        target.mkdir()
    output = tmp_path / "output-link"
    try:
        output.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are unavailable: {exc}")
    with pytest.raises(ExperimentEvidenceError, match="existing experiment output"):
        run_experiment_bundle(
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            config=generated_experiment.config,
            output_root=output,
            failure_count=2,
        )
    assert output.is_symlink()


def test_injected_training_failure_cleans_only_owned_staging(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "failed"
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    def fail_training(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected training failure")

    monkeypatch.setattr(bundle_module, "train_model", fail_training)
    with pytest.raises(ExperimentEvidenceError, match="injected training failure"):
        run_experiment_bundle(
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            config=generated_experiment.config,
            output_root=output,
            failure_count=2,
        )
    assert not output.exists()
    assert sentinel.read_text(encoding="utf-8") == "untouched"
    assert not list(tmp_path.glob(".image-colorizer-experiment-staging-*"))


@pytest.mark.parametrize("phase", ["after-checkpoints", "after-manifest"])
def test_injected_post_training_failure_exposes_no_bundle(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    phase: str,
) -> None:
    output = tmp_path / phase

    def fail(selected_phase: str) -> None:
        if selected_phase == phase:
            raise RuntimeError(f"injected {phase} failure")

    with pytest.raises(ExperimentEvidenceError, match=f"injected {phase} failure"):
        run_experiment_bundle(
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            config=generated_experiment.config,
            output_root=output,
            failure_count=2,
            _failure_hook=fail,
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".image-colorizer-experiment-staging-*"))


def test_publication_race_preserves_caller_destination(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    output = tmp_path / "race"
    sentinel = output / "caller.txt"

    def create_destination(phase: str) -> None:
        if phase == "after-manifest":
            output.mkdir()
            sentinel.write_text("caller-owned", encoding="utf-8")

    with pytest.raises(ExperimentEvidenceError, match="destination appeared"):
        run_experiment_bundle(
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
            config=generated_experiment.config,
            output_root=output,
            failure_count=2,
            _failure_hook=create_destination,
        )
    assert sentinel.read_text(encoding="utf-8") == "caller-owned"


def test_root_manifest_tampering_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw["best_validation_loss"] += 1.0
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, raw)
    with pytest.raises(ExperimentValidationError, match="Bundle integrity hash"):
        validate_experiment_bundle(bundle)


def test_effective_config_tampering_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8"))
    raw["app_config"]["training"]["batch_size"] += 1
    write_canonical_json(bundle / EFFECTIVE_CONFIG_PATH, raw)
    with pytest.raises(ExperimentValidationError, match="Artifact SHA-256"):
        validate_experiment_bundle(bundle)


@pytest.mark.parametrize(
    "relative",
    [BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH],
)
def test_checkpoint_truncation_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    relative: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    (bundle / relative).write_bytes(b"truncated")
    with pytest.raises(ExperimentValidationError, match="Artifact SHA-256"):
        validate_experiment_bundle(bundle)


def test_exact_training_checkpoint_bytes_are_published_unchanged(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}
    original_train = bundle_module.train_model

    def capture_training_outputs(*args: Any, **kwargs: Any) -> Any:
        summary = original_train(*args, **kwargs)
        captured["best"] = sha256_file(summary.best_checkpoint)
        captured["last"] = sha256_file(summary.last_checkpoint)
        return summary

    monkeypatch.setattr(bundle_module, "train_model", capture_training_outputs)
    output = tmp_path / "exact-checkpoints"
    run_experiment_bundle(
        prepared_root=generated_experiment.prepared,
        source_root=generated_experiment.source,
        config=generated_experiment.config,
        output_root=output,
        failure_count=2,
    )
    assert captured == {
        "best": sha256_file(output / BEST_CHECKPOINT_PATH),
        "last": sha256_file(output / LAST_CHECKPOINT_PATH),
    }
    for relative in (BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH):
        checkpoint = read_checkpoint(output / relative, torch.device("cpu"))
        assert "experiment_evidence_role" not in checkpoint
        assert ".image-colorizer-experiment-staging-" in (
            checkpoint["effective_config"]["model"]["path"]
        )


def test_checkpoint_role_swapping_is_rejected_after_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    best = bundle / BEST_CHECKPOINT_PATH
    last = bundle / LAST_CHECKPOINT_PATH
    best_bytes, last_bytes = best.read_bytes(), last.read_bytes()
    best.write_bytes(last_bytes)
    last.write_bytes(best_bytes)
    root = _root(bundle)
    for relative in (BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH):
        record = next(item for item in root.artifacts if item.path == relative)
        record.sha256 = sha256_file(bundle / relative)
        record.byte_size = (bundle / relative).stat().st_size
    _write_root(bundle, root)
    with pytest.raises(ExperimentValidationError, match="best checkpoint role-record sha256"):
        validate_experiment_bundle(bundle)


def test_identical_best_and_last_checkpoint_bytes_are_accepted_for_both_roles(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    last_bytes = (bundle / LAST_CHECKPOINT_PATH).read_bytes()
    (bundle / BEST_CHECKPOINT_PATH).write_bytes(last_bytes)
    root = _root(bundle)
    _rehash_artifact(bundle, root, BEST_CHECKPOINT_PATH)
    _rehash_artifact(bundle, root, LAST_CHECKPOINT_PATH)
    _write_root(bundle, root)
    summary = validate_experiment_bundle(bundle)
    assert summary.checkpoints_verified is True
    assert sha256_file(bundle / BEST_CHECKPOINT_PATH) == sha256_file(bundle / LAST_CHECKPOINT_PATH)


@pytest.mark.parametrize(
    ("field", "delta"),
    [
        ("model_parameter_count", 1),
        ("completed_epoch", 1),
        ("global_optimizer_step", 1),
        ("best_metric", 0.25),
        ("best_metric_epoch", 1),
    ],
)
def test_complete_checkpoint_role_record_fields_are_validated_after_root_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    field: str,
    delta: float,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    root = _root(bundle)
    record = next(item for item in root.checkpoints if item.role == "best")
    setattr(record, field, getattr(record, field) + delta)
    _write_root(bundle, root)
    with pytest.raises(
        ExperimentValidationError,
        match=rf"best checkpoint role-record .*{field}",
    ):
        validate_experiment_bundle(bundle)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("role", "last"),
        ("path", LAST_CHECKPOINT_PATH),
        ("sha256", "0" * 64),
        ("best_metric_name", "altered_validation_metric"),
    ],
)
def test_checkpoint_role_identity_fields_are_rejected_after_root_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    field: str,
    replacement: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw["checkpoints"][0][field] = replacement
    _write_raw_root_with_integrity(bundle, raw)
    with pytest.raises(
        ExperimentValidationError,
        match=r"Invalid JSON artifact|best checkpoint role-record",
    ):
        validate_experiment_bundle(bundle)


def test_checkpoint_substitution_is_rejected_after_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    substituted = bundle / BEST_CHECKPOINT_PATH
    substituted.write_bytes(
        (generated_experiment.changed_seed_bundle / BEST_CHECKPOINT_PATH).read_bytes()
    )
    root = _root(bundle)
    _rehash_artifact(bundle, root, BEST_CHECKPOINT_PATH)
    _write_root(bundle, root)
    with pytest.raises(
        ExperimentValidationError,
        match=r"role-record|scientific configuration",
    ):
        validate_experiment_bundle(bundle)


def test_history_tampering_is_rejected_after_root_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    history = HistoryEvidence.model_validate_json(
        (bundle / HISTORY_PATH).read_text(encoding="utf-8")
    )
    history.train_losses[0] += 0.25
    write_canonical_json(bundle / HISTORY_PATH, history)
    root = _root(bundle)
    _rehash_artifact(bundle, root, HISTORY_PATH)
    _write_root(bundle, root)
    with pytest.raises(ExperimentValidationError, match="complete recorded history"):
        validate_experiment_bundle(bundle)


def test_coordinated_metric_aggregate_selection_and_root_rehash_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    samples = SampleMetricsDocument.model_validate_json(
        (bundle / SAMPLES_PATH).read_text(encoding="utf-8")
    )
    samples.samples[0].model.psnr += 5.0
    samples.samples[0].rank_model_psnr = samples.samples[0].model.psnr
    write_canonical_json(bundle / SAMPLES_PATH, samples)
    selection = select_failures(samples.samples, 2)
    write_canonical_json(bundle / FAILURES_PATH, selection)
    root = _root(bundle)
    root.aggregates = aggregate_sample_metrics(samples.samples)
    _rehash_artifact(bundle, root, SAMPLES_PATH)
    _rehash_artifact(bundle, root, FAILURES_PATH)
    _write_root(bundle, root)
    validate_experiment_bundle(bundle)
    with pytest.raises(ExperimentValidationError, match="model PSNR mismatch"):
        validate_experiment_bundle(
            bundle,
            prepared_root=generated_experiment.prepared,
            source_root=generated_experiment.source,
        )


def test_failure_selection_tampering_is_rejected_after_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    selection = FailureSelection.model_validate_json(
        (bundle / FAILURES_PATH).read_text(encoding="utf-8")
    )
    selection.selected_source_ids.reverse()
    write_canonical_json(bundle / FAILURES_PATH, selection)
    root = _root(bundle)
    _rehash_artifact(bundle, root, FAILURES_PATH)
    _write_root(bundle, root)
    with pytest.raises(ExperimentValidationError, match="Failure selection"):
        validate_experiment_bundle(bundle)


def test_coordinated_failure_count_policy_drift_is_rejected_at_both_levels(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    samples = SampleMetricsDocument.model_validate_json(
        (bundle / SAMPLES_PATH).read_text(encoding="utf-8")
    )
    replacement = select_failures(samples.samples, 1)
    write_canonical_json(bundle / FAILURES_PATH, replacement)
    root = _root(bundle)
    root.requested_failure_count = 1
    root.selected_failure_count = 1
    with Image.open(bundle / GRID_PATH) as original_grid:
        one_row = original_grid.crop((0, 0, root.grid_width, 8)).convert("RGB")
        one_row.save(
            bundle / GRID_PATH,
            format="PNG",
            compress_level=9,
            optimize=False,
        )
    root.grid_height = 8
    _rehash_artifact(bundle, root, FAILURES_PATH)
    _rehash_artifact(bundle, root, GRID_PATH)
    _write_root(bundle, root)
    for prepared in (None, generated_experiment.prepared):
        with pytest.raises(
            ExperimentValidationError,
            match="requested failure count disagrees with semantic experiment policy",
        ):
            validate_experiment_bundle(
                bundle,
                prepared_root=prepared,
            )


def test_grid_tampering_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    (bundle / GRID_PATH).write_bytes(b"not-a-grid")
    with pytest.raises(ExperimentValidationError, match="Artifact SHA-256"):
        validate_experiment_bundle(bundle)


def test_coordinated_replacement_grid_and_hash_rewrite_fails_prepared_validation(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    root = _root(bundle)
    Image.new(
        "RGB",
        (root.grid_width, root.grid_height),
        (0, 0, 0),
    ).save(bundle / GRID_PATH, format="PNG", compress_level=9, optimize=False)
    _rehash_artifact(bundle, root, GRID_PATH)
    _write_root(bundle, root)
    validate_experiment_bundle(bundle)
    with pytest.raises(ExperimentValidationError, match=r"independent.*reconstruction"):
        validate_experiment_bundle(
            bundle,
            prepared_root=generated_experiment.prepared,
        )


def test_prepared_root_manifest_byte_mismatch_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    prepared = tmp_path / "prepared"
    shutil.copytree(generated_experiment.prepared, prepared)
    raw = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    raw["source_metadata"]["notes"] = "coordinated but different optional note"
    prepared_root = PreparedRootManifest.model_validate(raw)
    entries = []
    for split in ("train", "validation", "test"):
        manifest = SplitManifest.model_validate_json(
            (prepared / "manifests" / f"{split}.json").read_text(encoding="utf-8")
        )
        entries.extend(manifest.entries)
    prepared_root.canonical_split_hash = canonical_split_hash(prepared_root, entries)
    write_canonical_json(prepared / "manifest.json", prepared_root)
    with pytest.raises(
        ExperimentValidationError,
        match="binding disagrees with the authoritative prepared manifest",
    ):
        validate_experiment_bundle(
            generated_experiment.bundle,
            prepared_root=prepared,
        )


def test_prepared_split_hash_mismatch_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    prepared = tmp_path / "prepared"
    shutil.copytree(generated_experiment.prepared, prepared)
    raw = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    raw["canonical_split_hash"] = "0" * 64
    write_canonical_json(prepared / "manifest.json", raw)
    with pytest.raises(ExperimentValidationError, match="Prepared-bound dataset validation"):
        validate_experiment_bundle(
            generated_experiment.bundle,
            prepared_root=prepared,
        )


@pytest.mark.parametrize(
    "identifier_field",
    ["dataset_identifier", "split_identifier"],
)
def test_noncanonical_prepared_binding_identifier_is_rejected_after_root_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    identifier_field: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    original_root = _root(bundle)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    config_field = {
        "dataset_identifier": "identifier",
        "split_identifier": "split_identifier",
    }[identifier_field]
    prefix = {
        "dataset_identifier": "prepared-manifest-sha256:",
        "split_identifier": "sha256:",
    }[identifier_field]
    replacement = f"{prefix}{'0' * 64}"
    raw["dataset_binding"][identifier_field] = replacement

    effective_raw = json.loads((bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8"))
    effective_raw["app_config"]["dataset"][config_field] = replacement
    effective = EffectiveExperimentConfiguration.model_validate(effective_raw)
    write_canonical_json(bundle / EFFECTIVE_CONFIG_PATH, effective)

    for relative in (BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH):
        checkpoint = read_checkpoint(bundle / relative, torch.device("cpu"))
        checkpoint[identifier_field] = replacement
        checkpoint["effective_config"]["dataset"][config_field] = replacement
        checkpoint["resume_critical_config"]["dataset"][config_field] = replacement
        torch.save(checkpoint, bundle / relative)

    raw["effective_config_sha256"] = sha256_file(bundle / EFFECTIVE_CONFIG_PATH)
    raw["semantic_configuration_hash"] = semantic_configuration_hash(effective)
    raw["semantic_experiment_id"] = semantic_experiment_id(
        dataset_binding=original_root.dataset_binding,
        semantic_config_hash=raw["semantic_configuration_hash"],
        code_sha=raw["code_sha"],
        model_architecture=raw["model_architecture"],
        model_parameter_count=raw["model_parameter_count"],
        metric_implementations=raw["metric_implementations"],
        baseline_implementations=raw["baseline_implementations"],
    )
    for artifact in raw["artifacts"]:
        path = bundle / artifact["path"]
        artifact["sha256"] = sha256_file(path)
        artifact["byte_size"] = path.stat().st_size
    for checkpoint_record in raw["checkpoints"]:
        checkpoint_record["sha256"] = sha256_file(bundle / checkpoint_record["path"])
    _write_raw_root_with_integrity(bundle, raw)
    for prepared in (None, generated_experiment.prepared):
        with pytest.raises(
            ExperimentValidationError,
            match="identifier is not canonical",
        ):
            validate_experiment_bundle(bundle, prepared_root=prepared)


@pytest.mark.parametrize(
    ("metadata_field", "replacement"),
    [
        ("source_name", "altered-source"),
        ("source_version", "altered-version"),
        ("source_reference", "altered-reference"),
        ("license", "Apache-2.0"),
        ("license_reference", "https://example.invalid/license"),
        ("retrieval_date", "2026-07-28"),
        ("preprocessing_version", "prepared-rgb-v2"),
    ],
)
def test_prepared_binding_metadata_drift_is_rejected_after_root_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    metadata_field: str,
    replacement: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    root = _root(bundle)
    setattr(root.dataset_binding.source_metadata, metadata_field, replacement)
    _write_root(bundle, root)
    assert validate_experiment_bundle(bundle).valid is True
    with pytest.raises(
        ExperimentValidationError,
        match="binding disagrees with the authoritative prepared manifest",
    ):
        validate_experiment_bundle(
            bundle,
            prepared_root=generated_experiment.prepared,
        )


def test_source_id_ordering_mismatch_is_rejected_after_rehash(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    samples = SampleMetricsDocument.model_validate_json(
        (bundle / SAMPLES_PATH).read_text(encoding="utf-8")
    )
    samples.samples.reverse()
    write_canonical_json(bundle / SAMPLES_PATH, samples)
    root = _root(bundle)
    _rehash_artifact(bundle, root, SAMPLES_PATH)
    _write_root(bundle, root)
    with pytest.raises(ExperimentValidationError, match="canonical source-ID order"):
        validate_experiment_bundle(bundle)


def test_metric_implementation_mismatch_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    root = _root(bundle)
    root.metric_implementations["psnr"] = "tampered-psnr"
    effective = EffectiveExperimentConfiguration.model_validate_json(
        (bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8")
    )
    root.semantic_experiment_id = semantic_experiment_id(
        dataset_binding=root.dataset_binding,
        semantic_config_hash=root.semantic_configuration_hash,
        code_sha=root.code_sha,
        model_architecture=root.model_architecture,
        model_parameter_count=root.model_parameter_count,
        metric_implementations=root.metric_implementations,
        baseline_implementations=root.baseline_implementations,
    )
    del effective
    _write_root(bundle, root)
    with pytest.raises(ExperimentValidationError, match="Metric implementation identifiers"):
        validate_experiment_bundle(bundle)


def test_absolute_path_injection_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EFFECTIVE_CONFIG_PATH).read_text(encoding="utf-8"))
    raw["app_config"]["model"]["path"] = "C:/absolute/checkpoints"
    write_canonical_json(bundle / EFFECTIVE_CONFIG_PATH, raw)
    root = _root(bundle)
    _rehash_artifact(bundle, root, EFFECTIVE_CONFIG_PATH)
    root.effective_config_sha256 = sha256_file(bundle / EFFECTIVE_CONFIG_PATH)
    _write_root(bundle, root)
    with pytest.raises(ExperimentValidationError, match="fixed logical path tokens"):
        validate_experiment_bundle(bundle)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 1, "Unsupported experiment schema version"),
        (
            "experiment_algorithm_version",
            "colorizer-experiment-v1",
            "Unsupported experiment algorithm version",
        ),
    ],
)
def test_unsupported_versions_are_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
    field: str,
    value: Any,
    message: str,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw[field] = value
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, raw)
    with pytest.raises(ExperimentValidationError, match=message):
        validate_experiment_bundle(bundle)


def test_unknown_root_fields_are_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw["unknown_evidence"] = "must fail"
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, raw)
    with pytest.raises(ExperimentValidationError, match="Extra inputs are not permitted"):
        validate_experiment_bundle(bundle)


def test_coordinated_artifact_metadata_tampering_is_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    raw = json.loads((bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw["artifacts"][0]["schema_or_algorithm_version"] = "semantic-config-schema-v1"
    raw["bundle_integrity_hash"] = "0" * 64
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, raw)
    with pytest.raises(ExperimentValidationError, match="Artifact metadata is invalid"):
        validate_experiment_bundle(bundle)


def test_missing_and_unexpected_files_are_rejected(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    missing = _copy_bundle(generated_experiment, tmp_path, "missing")
    (missing / HISTORY_PATH).unlink()
    with pytest.raises(ExperimentValidationError, match="missing fixed file"):
        validate_experiment_bundle(missing)

    unexpected = _copy_bundle(generated_experiment, tmp_path, "unexpected")
    (unexpected / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ExperimentValidationError, match="unexpected file"):
        validate_experiment_bundle(unexpected)

    unexpected_directory = _copy_bundle(generated_experiment, tmp_path, "unexpected-directory")
    (unexpected_directory / "arbitrary-empty-directory").mkdir()
    with pytest.raises(ExperimentValidationError, match="unexpected directory"):
        validate_experiment_bundle(unexpected_directory)


def test_bundle_symlink_is_rejected_when_supported(
    generated_experiment: GeneratedExperiment,
    tmp_path: Path,
) -> None:
    bundle = _copy_bundle(generated_experiment, tmp_path)
    target = bundle / HISTORY_PATH
    link = bundle / "history-link.json"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"File symlinks are unavailable: {exc}")
    with pytest.raises(ExperimentValidationError, match="symlink"):
        validate_experiment_bundle(bundle)


def test_source_prepared_and_operator_config_are_preserved(
    generated_experiment: GeneratedExperiment,
) -> None:
    assert _tree_hashes(generated_experiment.source) == generated_experiment.source_hashes
    assert _tree_hashes(generated_experiment.prepared) == generated_experiment.prepared_hashes
    assert generated_experiment.config.model.path == (
        generated_experiment.root / "operator-model-path"
    )
    assert not generated_experiment.config.model.path.exists()


def test_cli_surfaces_emit_json_and_actionable_errors(
    generated_experiment: GeneratedExperiment,
) -> None:
    validation = runner.invoke(
        cli.app,
        [
            "validate-experiment",
            "--experiment",
            str(generated_experiment.bundle),
        ],
    )
    assert validation.exit_code == 0, validation.output
    payload = json.loads(validation.stdout)
    assert payload["valid"] is True
    assert payload["prepared_verified"] is False

    failure = runner.invoke(
        cli.app,
        [
            "validate-experiment",
            "--experiment",
            str(generated_experiment.root / "missing"),
        ],
    )
    assert failure.exit_code != 0
    assert failure.stdout == ""
    assert "does not exist" in failure.stderr


def test_selection_cli_surfaces_and_actionable_errors(
    generated_selection_experiment: GeneratedSelectionBoundExperiment,
    tmp_path: Path,
) -> None:
    generated = generated_selection_experiment
    experiment_help = runner.invoke(cli.app, ["experiment", "--help"])
    validation_help = runner.invoke(cli.app, ["validate-experiment", "--help"])
    assert experiment_help.exit_code == 0
    assert validation_help.exit_code == 0
    assert "--selection" in experiment_help.stdout
    assert "--selection" in validation_help.stdout

    config_path = tmp_path / "selection-config.json"
    config_path.write_text(
        json.dumps(generated.config.model_dump(mode="json")),
        encoding="utf-8",
    )
    missing_creation_selection = runner.invoke(
        cli.app,
        [
            "experiment",
            "--prepared",
            str(generated.prepared),
            "--source",
            str(generated.source),
            "--config",
            str(config_path),
            "--output",
            str(tmp_path / "missing-creation-selection"),
        ],
    )
    assert missing_creation_selection.exit_code != 0
    assert missing_creation_selection.stdout == ""
    assert "--selection evidence is required" in missing_creation_selection.stderr

    missing_validation_selection = runner.invoke(
        cli.app,
        [
            "validate-experiment",
            "--experiment",
            str(generated.bundle),
            "--prepared",
            str(generated.prepared),
            "--source",
            str(generated.source),
        ],
    )
    assert missing_validation_selection.exit_code != 0
    assert missing_validation_selection.stdout == ""
    assert "--selection evidence is required" in missing_validation_selection.stderr

    selection_without_source = runner.invoke(
        cli.app,
        [
            "validate-experiment",
            "--experiment",
            str(generated.bundle),
            "--prepared",
            str(generated.prepared),
            "--selection",
            str(generated.selection_path),
        ],
    )
    assert selection_without_source.exit_code != 0
    assert selection_without_source.stdout == ""
    assert "--selection requires --source" in selection_without_source.stderr

    successful_validation = runner.invoke(
        cli.app,
        [
            "validate-experiment",
            "--experiment",
            str(generated.bundle),
            "--prepared",
            str(generated.prepared),
            "--source",
            str(generated.source),
            "--selection",
            str(generated.selection_path),
        ],
    )
    assert successful_validation.exit_code == 0, successful_validation.output
    payload = json.loads(successful_validation.stdout)
    assert payload["prepared_verified"] is True
    assert payload["source_verified"] is True
    assert payload["selection_verified"] is True


def test_experiment_cli_threads_canonical_selection(
    generated_selection_experiment: GeneratedSelectionBoundExperiment,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated = generated_selection_experiment
    config_path = tmp_path / "selection-cli-config.json"
    config_path.write_text(
        json.dumps(generated.config.model_dump(mode="json")),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> ExperimentRunSummary:
        captured.update(kwargs)
        return ExperimentRunSummary(
            semantic_experiment_id="1" * 64,
            bundle_integrity_hash="2" * 64,
            source_verified=True,
            selection_verified=True,
            sample_count=2,
            selected_failure_count=1,
        )

    monkeypatch.setattr(cli, "run_experiment_bundle", fake_run)
    result = runner.invoke(
        cli.app,
        [
            "experiment",
            "--prepared",
            str(generated.prepared),
            "--source",
            str(generated.source),
            "--selection",
            str(generated.selection_path),
            "--config",
            str(config_path),
            "--output",
            str(tmp_path / "selection-cli-output"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["selection_path"] == generated.selection_path
    assert captured["selection_manifest"] == generated.selection_manifest
    assert captured["selection_manifest_sha256"] == generated.selection_sha256


def test_experiment_cli_success_is_json_only_with_stubbed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated_experiment: GeneratedExperiment,
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(generated_experiment.config.model_dump(mode="json")),
        encoding="utf-8",
    )

    def fake_run(**kwargs: Any) -> ExperimentRunSummary:
        return ExperimentRunSummary(
            semantic_experiment_id="1" * 64,
            bundle_integrity_hash="2" * 64,
            source_verified=False,
            selection_verified=False,
            sample_count=2,
            selected_failure_count=1,
        )

    monkeypatch.setattr(cli, "run_experiment_bundle", fake_run)
    result = runner.invoke(
        cli.app,
        [
            "experiment",
            "--prepared",
            str(generated_experiment.prepared),
            "--config",
            str(config_path),
            "--output",
            str(tmp_path / "output"),
            "--failure-count",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["schema_version"] == 3


def test_streaming_mean_color_matches_tensor_fit() -> None:
    import torch

    from image_colorizer.metrics import MeanColorBaseline

    first = torch.arange(0, 48, dtype=torch.float32).view(1, 3, 4, 4) / 48
    second = torch.flip(first, dims=(2, 3))
    concatenated = MeanColorBaseline().fit(torch.cat([first, second]))
    streamed = MeanColorBaseline().fit_batches([first, second])
    assert streamed.pixel_count == 32
    assert concatenated.mean_color is not None
    assert streamed.mean_color is not None
    assert torch.equal(concatenated.mean_color, streamed.mean_color)
