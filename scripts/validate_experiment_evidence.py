"""Prove generated-only experiment determinism and coordinated tamper rejection."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from image_colorizer.atomic_publication import OwnedStaging  # noqa: E402
from image_colorizer.configuration import AppConfig  # noqa: E402
from image_colorizer.data_preparation import prepare_dataset  # noqa: E402
from image_colorizer.data_preparation.canonical import (  # noqa: E402
    write_canonical_json,
)
from image_colorizer.data_preparation.schemas import SourceMetadata  # noqa: E402
from image_colorizer.experiment_evidence import (  # noqa: E402
    ExperimentEvidenceError,
    ExperimentValidationError,
    bundle as bundle_module,
    run_experiment_bundle,
    validate_experiment_bundle,
)
from image_colorizer.experiment_evidence.canonical import (  # noqa: E402
    bundle_integrity_hash,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from image_colorizer.experiment_evidence.evaluation import (  # noqa: E402
    aggregate_sample_metrics,
    select_failures,
)
from image_colorizer.experiment_evidence.schemas import (  # noqa: E402
    BEST_CHECKPOINT_PATH,
    EFFECTIVE_CONFIG_PATH,
    EXPERIMENT_MANIFEST_PATH,
    FAILURES_PATH,
    FIXED_ARTIFACT_PATHS,
    GRID_PATH,
    HISTORY_PATH,
    LAST_CHECKPOINT_PATH,
    SAMPLES_PATH,
    FailureSelection,
    RootExperimentManifest,
    SampleMetricsDocument,
)
from image_colorizer.training import read_checkpoint  # noqa: E402


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _generate_source(root: Path) -> Path:
    source = root / "source"
    source.mkdir()
    for index in range(8):
        image = Image.new("RGB", (12, 10))
        pixels = image.load()
        assert pixels is not None
        for y in range(image.height):
            for x in range(image.width):
                pixels[x, y] = (
                    (index * 37 + x * 17 + y * 3) % 256,
                    (index * 53 + x * 7 + y * 19) % 256,
                    (index * 71 + x * 13 + y * 11) % 256,
                )
        image.save(source / f"source_{index:02d}.png", format="PNG", compress_level=6)
    return source


def _prepare(source: Path, prepared: Path) -> None:
    metadata = SourceMetadata.model_validate(
        {
            "source_name": "generated-phase-2b-script",
            "source_version": "1",
            "source_reference": "temporary-generated-validation-data",
            "license": "CC-BY-4.0",
            "license_reference": None,
            "retrieval_date": "2026-07-27",
            "preprocessing_version": "prepared-rgb-v1",
            "notes": "Generated only in a temporary validation directory.",
            "source_to_group_mapping": {},
        }
    )
    prepare_dataset(
        source_root=source,
        metadata=metadata,
        output_root=prepared,
        seed=2026,
        train_ratio=0.5,
        validation_ratio=0.25,
        test_ratio=0.25,
        near_duplicate_threshold=4,
    )


def _config(root: Path, prepared: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "directories": {
                "data": {
                    "train": str(prepared / "train"),
                    "val": str(prepared / "validation"),
                    "test": str(prepared / "test"),
                    "play_data": str(root / "play"),
                    "play_data_output": str(root / "play" / "output"),
                    "stage_data": str(root / "stage"),
                },
                "models": str(root / "operator-model-path"),
                "config": str(root / "config"),
                "tests": str(root / "tests"),
            },
            "model": {
                "name": "GrayToColorUNet",
                "architecture": "model_parts/unet.py",
                "path": str(root / "operator-model-path"),
                "file_name": "generated.pt",
                "in_channels": 1,
                "out_channels": 3,
                "base_features": 2,
            },
            "output_contract": {
                "target_representation": "RGB",
                "input_range": "[0, 1]",
                "target_range": "[0, 1]",
                "model_output_range": "[0, 1]",
                "output_activation": "sigmoid",
            },
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "accumulation_steps": 1,
                "num_workers": 0,
                "pin_memory": False,
                "shuffle": False,
                "early_stopping": False,
                "early_stopping_patience": 2,
                "step_decrease_interval": 1,
                "img_height": 8,
                "img_width": 8,
                "augmentations": [],
                "mixed_precision": False,
            },
            "loss": {"l1_weight": 1.0, "mse_weight": 1.0},
            "optimizer": {
                "type": "sgd",
                "params": {"lr": 0.01, "weight_decay": 0.0},
            },
            "scheduler": {
                "type": "StepLR",
                "params": {"step_size": 1, "gamma": 0.8},
            },
            "metrics": {
                "psnr": {
                    "enabled": True,
                    "max_pixel": 1.0,
                    "eps": 1e-10,
                    "reduction": "mean",
                },
                "ssim": {
                    "enabled": True,
                    "data_range": 1.0,
                    "window_size": 7,
                    "sigma": 1.5,
                },
            },
            "dataset": {"identifier": None, "split_identifier": None},
            "runtime": {
                "seed": 123,
                "deterministic_algorithms": True,
                "cudnn_benchmark": False,
                "preferred_device": "cpu",
                "logging": {
                    "level": "INFO",
                    "timestamp_format": "%Y-%m-%d %H:%M:%S",
                },
            },
        }
    )


def _root(bundle: Path) -> RootExperimentManifest:
    return RootExperimentManifest.model_validate_json(
        (bundle / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8")
    )


def _rehash(bundle: Path, root: RootExperimentManifest, relative: str) -> None:
    path = bundle / relative
    record = next(item for item in root.artifacts if item.path == relative)
    record.sha256 = sha256_file(path)
    record.byte_size = path.stat().st_size
    for checkpoint in root.checkpoints:
        if checkpoint.path == relative:
            checkpoint.sha256 = record.sha256


def _write_root(bundle: Path, root: RootExperimentManifest) -> None:
    root.bundle_integrity_hash = bundle_integrity_hash(root)
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, root)


def _write_raw_root(bundle: Path, raw: dict[str, Any]) -> None:
    identity = dict(raw)
    identity.pop("bundle_integrity_hash", None)
    raw["bundle_integrity_hash"] = sha256_bytes(canonical_json_bytes(identity))
    write_canonical_json(bundle / EXPERIMENT_MANIFEST_PATH, raw)


def _run_with_fixed_execution_path(
    *,
    root: Path,
    source: Path,
    prepared: Path,
    config: AppConfig,
    output: Path,
) -> tuple[Any, dict[str, str]]:
    original_create = bundle_module.create_owned_staging
    original_train = bundle_module.train_model
    staging = root / ".fixed-experiment-execution"
    captured: dict[str, str] = {}

    def create_fixed(
        output_root: Path,
        *,
        prefix: str,
        marker_name: str,
    ) -> OwnedStaging:
        if output_root != output:
            raise RuntimeError("Fixed execution path received an unexpected output.")
        staging.mkdir()
        owned = OwnedStaging(
            path=staging,
            owner_token="generated-script-owner",
            marker_name=marker_name,
            prefix=prefix,
        )
        owned.marker_path.write_text(
            json.dumps({"owner_token": owned.owner_token}),
            encoding="utf-8",
        )
        return owned

    def capture_training_outputs(*args: Any, **kwargs: Any) -> Any:
        summary = original_train(*args, **kwargs)
        captured["best"] = sha256_file(summary.best_checkpoint)
        captured["last"] = sha256_file(summary.last_checkpoint)
        return summary

    bundle_module.create_owned_staging = create_fixed
    bundle_module.train_model = capture_training_outputs
    try:
        summary = run_experiment_bundle(
            prepared_root=prepared,
            source_root=source,
            config=config,
            output_root=output,
            failure_count=2,
        )
    finally:
        bundle_module.create_owned_staging = original_create
        bundle_module.train_model = original_train
    return summary, captured


def _expect_rejection(label: str, action: Callable[[], Any]) -> str:
    try:
        action()
    except (ExperimentEvidenceError, ExperimentValidationError) as exc:
        return f"{label}: {type(exc).__name__}"
    raise RuntimeError(f"{label} was unexpectedly accepted.")


def _tamper_metric(original: Path, destination: Path, prepared: Path) -> str:
    shutil.copytree(original, destination)
    samples = SampleMetricsDocument.model_validate_json(
        (destination / SAMPLES_PATH).read_text(encoding="utf-8")
    )
    samples.samples[0].model.psnr += 5.0
    samples.samples[0].rank_model_psnr = samples.samples[0].model.psnr
    write_canonical_json(destination / SAMPLES_PATH, samples)
    write_canonical_json(destination / FAILURES_PATH, select_failures(samples.samples, 2))
    root = _root(destination)
    root.aggregates = aggregate_sample_metrics(samples.samples)
    _rehash(destination, root, SAMPLES_PATH)
    _rehash(destination, root, FAILURES_PATH)
    _write_root(destination, root)
    validate_experiment_bundle(destination)
    return _expect_rejection(
        "coordinated metric/root rehash",
        lambda: validate_experiment_bundle(destination, prepared_root=prepared),
    )


def _tamper_checkpoints(original: Path, destination: Path) -> str:
    shutil.copytree(original, destination)
    best = destination / BEST_CHECKPOINT_PATH
    best.write_bytes(b"truncated-checkpoint")
    root = _root(destination)
    _rehash(destination, root, BEST_CHECKPOINT_PATH)
    _write_root(destination, root)
    return _expect_rejection(
        "checkpoint truncation/root rehash",
        lambda: validate_experiment_bundle(destination),
    )


def _tamper_selection(original: Path, destination: Path) -> str:
    shutil.copytree(original, destination)
    selection = FailureSelection.model_validate_json(
        (destination / FAILURES_PATH).read_text(encoding="utf-8")
    )
    selection.selected_source_ids.reverse()
    write_canonical_json(destination / FAILURES_PATH, selection)
    root = _root(destination)
    _rehash(destination, root, FAILURES_PATH)
    _write_root(destination, root)
    return _expect_rejection(
        "coordinated failure selection/root rehash",
        lambda: validate_experiment_bundle(destination),
    )


def _tamper_grid(original: Path, destination: Path, prepared: Path) -> str:
    shutil.copytree(original, destination)
    root = _root(destination)
    Image.new("RGB", (root.grid_width, root.grid_height), (0, 0, 0)).save(
        destination / GRID_PATH,
        format="PNG",
        compress_level=9,
        optimize=False,
    )
    _rehash(destination, root, GRID_PATH)
    _write_root(destination, root)
    validate_experiment_bundle(destination)
    return _expect_rejection(
        "coordinated grid/root rehash",
        lambda: validate_experiment_bundle(destination, prepared_root=prepared),
    )


def _tamper_failure_policy(original: Path, destination: Path) -> str:
    shutil.copytree(original, destination)
    samples = SampleMetricsDocument.model_validate_json(
        (destination / SAMPLES_PATH).read_text(encoding="utf-8")
    )
    write_canonical_json(destination / FAILURES_PATH, select_failures(samples.samples, 1))
    root = _root(destination)
    root.requested_failure_count = 1
    root.selected_failure_count = 1
    with Image.open(destination / GRID_PATH) as grid:
        one_row = grid.crop((0, 0, root.grid_width, 8)).convert("RGB")
        one_row.save(
            destination / GRID_PATH,
            format="PNG",
            compress_level=9,
            optimize=False,
        )
    root.grid_height = 8
    _rehash(destination, root, FAILURES_PATH)
    _rehash(destination, root, GRID_PATH)
    _write_root(destination, root)
    return _expect_rejection(
        "failure-policy drift/root rehash",
        lambda: validate_experiment_bundle(destination),
    )


def _tamper_prepared_metadata(
    original: Path,
    destination: Path,
    prepared: Path,
) -> str:
    shutil.copytree(original, destination)
    root = _root(destination)
    root.dataset_binding.source_metadata.source_name = "altered-generated-source"
    _write_root(destination, root)
    validate_experiment_bundle(destination)
    return _expect_rejection(
        "prepared metadata drift/root rehash",
        lambda: validate_experiment_bundle(destination, prepared_root=prepared),
    )


def _tamper_identifier(original: Path, destination: Path) -> str:
    for field in ("dataset_identifier", "split_identifier"):
        case = destination / field
        shutil.copytree(original, case)
        raw = json.loads((case / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
        raw["dataset_binding"][field] = f"altered-{field}"
        _write_raw_root(case, raw)
        _expect_rejection(
            f"noncanonical prepared {field}/root rehash",
            partial(validate_experiment_bundle, case),
        )
    return "noncanonical prepared identifiers/root rehash: 2/2 rejected"


def _tamper_role_record(original: Path, destination: Path) -> str:
    replacements: dict[str, object] = {
        "role": "last",
        "path": LAST_CHECKPOINT_PATH,
        "sha256": "0" * 64,
        "completed_epoch": 2,
        "global_optimizer_step": None,
        "best_metric_name": "altered-validation-metric",
        "best_metric": 123.0,
        "best_metric_epoch": 2,
        "model_parameter_count": 1,
    }
    for field, replacement in replacements.items():
        case = destination / field
        shutil.copytree(original, case)
        raw = json.loads((case / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
        if replacement is None:
            replacement = raw["checkpoints"][0][field] + 1
        raw["checkpoints"][0][field] = replacement
        _write_raw_root(case, raw)
        _expect_rejection(
            f"checkpoint role-record {field}/root rehash",
            partial(validate_experiment_bundle, case),
        )
    return f"complete checkpoint role-record/root rehash: {len(replacements)}/9 rejected"


def _tamper_zero_memory(original: Path, destination: Path) -> str:
    shutil.copytree(original, destination)
    raw = json.loads((destination / EXPERIMENT_MANIFEST_PATH).read_text(encoding="utf-8"))
    raw["runtime_evidence"]["cpu_process_peak_bytes"] = 0
    _write_raw_root(destination, raw)
    return _expect_rejection(
        "zero-memory evidence/root rehash",
        lambda: validate_experiment_bundle(destination),
    )


def _prove_runtime_mismatch_reporting(original: Path, destination: Path) -> bool:
    shutil.copytree(original, destination)
    root = _root(destination)
    root.runtime_provenance.dependencies[1].version = "0.0-runtime-drift"
    _write_root(destination, root)
    summary = validate_experiment_bundle(destination)
    if summary.runtime_environment_match:
        raise RuntimeError("Runtime dependency drift was not reported.")
    return True


def main() -> None:
    """Run the generated-only experiment evidence demonstration."""

    with tempfile.TemporaryDirectory(prefix="image-colorizer-experiment-smoke-") as name:
        temp_root = Path(name)
        source = _generate_source(temp_root)
        prepared = temp_root / "prepared"
        _prepare(source, prepared)
        source_before = _hash_tree(source)
        prepared_before = _hash_tree(prepared)
        config = _config(temp_root, prepared)
        first = temp_root / "experiment-first"
        second = temp_root / "experiment-second"

        first_summary, first_training_hashes = _run_with_fixed_execution_path(
            root=temp_root,
            source=source,
            prepared=prepared,
            config=config,
            output=first,
        )
        second_summary, second_training_hashes = _run_with_fixed_execution_path(
            root=temp_root,
            source=source,
            prepared=prepared,
            config=config,
            output=second,
        )
        first_validation = validate_experiment_bundle(
            first, prepared_root=prepared, source_root=source
        )
        second_validation = validate_experiment_bundle(
            second, prepared_root=prepared, source_root=source
        )

        deterministic_paths = list(FIXED_ARTIFACT_PATHS)
        differences = [
            relative
            for relative in deterministic_paths
            if (first / relative).read_bytes() != (second / relative).read_bytes()
        ]
        if differences:
            raise RuntimeError(f"Deterministic artifacts differ: {differences}")
        first_root = _root(first)
        second_root = _root(second)
        if first_summary.semantic_experiment_id != second_summary.semantic_experiment_id:
            raise RuntimeError("Repeated semantic experiment IDs differ.")
        if first_root.runtime_evidence == second_root.runtime_evidence:
            raise RuntimeError("Runtime evidence did not remain independently measured.")
        published_hashes = {
            "best": sha256_file(first / BEST_CHECKPOINT_PATH),
            "last": sha256_file(first / LAST_CHECKPOINT_PATH),
        }
        if first_training_hashes != published_hashes:
            raise RuntimeError("Published checkpoint bytes differ from raw training outputs.")
        if first_training_hashes != second_training_hashes:
            raise RuntimeError("Repeated raw checkpoint bytes differ at one logical path.")
        for relative in (BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH):
            checkpoint = read_checkpoint(first / relative, torch.device("cpu"))
            if "experiment_evidence_role" in checkpoint:
                raise RuntimeError("Experiment role was injected into a raw checkpoint.")
        if not (
            first_validation.runtime_environment_match
            and second_validation.runtime_environment_match
        ):
            raise RuntimeError("Generated validation runtime did not match recorded provenance.")

        existing = temp_root / "caller-owned-output"
        existing.write_text("caller-owned", encoding="utf-8")
        destination_rejection = _expect_rejection(
            "caller destination",
            lambda: run_experiment_bundle(
                prepared_root=prepared,
                source_root=source,
                config=config,
                output_root=existing,
                failure_count=2,
            ),
        )
        if existing.read_text(encoding="utf-8") != "caller-owned":
            raise RuntimeError("Caller-owned destination changed.")

        tamper_results = [
            _tamper_metric(first, temp_root / "tampered-metric", prepared),
            _tamper_checkpoints(first, temp_root / "tampered-checkpoints"),
            _tamper_selection(first, temp_root / "tampered-selection"),
            _tamper_grid(first, temp_root / "tampered-grid", prepared),
            _tamper_failure_policy(first, temp_root / "tampered-policy"),
            _tamper_prepared_metadata(
                first,
                temp_root / "tampered-prepared-metadata",
                prepared,
            ),
            _tamper_identifier(first, temp_root / "tampered-identifier"),
            _tamper_role_record(first, temp_root / "tampered-role-record"),
            _tamper_zero_memory(first, temp_root / "tampered-zero-memory"),
        ]
        runtime_mismatch_reported = _prove_runtime_mismatch_reporting(
            first,
            temp_root / "runtime-mismatch",
        )
        if _hash_tree(source) != source_before or _hash_tree(prepared) != prepared_before:
            raise RuntimeError("Source or prepared evidence changed during validation.")

        checkpoint_hashes = {
            role: sha256_file(first / relative)
            for role, relative in (
                ("best", BEST_CHECKPOINT_PATH),
                ("last", LAST_CHECKPOINT_PATH),
            )
        }
        deterministic_hashes = {
            relative: sha256_file(first / relative) for relative in deterministic_paths
        }
        print(
            json.dumps(
                {
                    "algorithm_version": first_root.experiment_algorithm_version,
                    "bundle_integrity_hashes_distinct": (
                        first_root.bundle_integrity_hash != second_root.bundle_integrity_hash
                    ),
                    "caller_destination_preserved": destination_rejection,
                    "checkpoint_hashes": checkpoint_hashes,
                    "deterministic_artifact_hashes": deterministic_hashes,
                    "effective_config_sha256": deterministic_hashes[EFFECTIVE_CONFIG_PATH],
                    "experiment_schema_version": first_root.schema_version,
                    "fixed_artifacts_byte_identical": True,
                    "history_sha256": deterministic_hashes[HISTORY_PATH],
                    "raw_checkpoint_bytes_preserved": True,
                    "prepared_unchanged": True,
                    "runtime_environment_match": True,
                    "runtime_mismatch_reported": runtime_mismatch_reported,
                    "runtime_excluded_from_semantic_identity": True,
                    "semantic_experiment_id": first_summary.semantic_experiment_id,
                    "source_unchanged": True,
                    "tamper_rejections": tamper_results,
                    "validations": [
                        first_validation.model_dump(mode="json"),
                        second_validation.model_dump(mode="json"),
                    ],
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
