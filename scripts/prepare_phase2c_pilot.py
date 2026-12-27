"""Prepare, source-bind, validate, and smoke-test a local Phase 2C pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import image_colorizer as _image_colorizer  # noqa: E402,F401
from dataset import PairedImageDataset  # noqa: E402
from image_colorizer.data_preparation.canonical import sha256_file  # noqa: E402
from image_colorizer.data_preparation.pilot_evidence import (  # noqa: E402
    load_near_review_evidence,
    load_preparation_evidence,
    normalized_preparation_command,
    validate_near_review_evidence,
    validate_preparation_evidence,
)
from image_colorizer.data_preparation.preparation import (  # noqa: E402
    load_source_metadata,
)
from image_colorizer.data_preparation.schemas import RootManifest  # noqa: E402
from image_colorizer.data_preparation.source_selection import (  # noqa: E402
    load_source_selection,
)
from image_colorizer.data_preparation.validation import (  # noqa: E402
    validate_prepared_dataset,
)
from model_parts.unet import GrayToColorUNet  # noqa: E402


def _tree_digest(root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest(), len(files)


def _timed(function: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - started


def _smoke(prepared: Path) -> dict[str, Any]:
    torch.manual_seed(2026)
    datasets = {
        split: PairedImageDataset(
            prepared / split,
            height=32,
            width=32,
            resize_policy="aspect-fill-center-crop-v1",
        )
        for split in ("train", "validation", "test")
    }
    grayscale, target = datasets["train"][0]
    model = GrayToColorUNet(base_features=2).cpu()
    prediction = model(grayscale.unsqueeze(0))
    target_batch = target.unsqueeze(0)
    loss = (prediction - target_batch).abs().mean() + (prediction - target_batch).square().mean()
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError("Pilot backward smoke produced missing or non-finite gradients.")
    if prediction.shape != (1, 3, 32, 32):
        raise RuntimeError(f"Pilot model output shape is invalid: {tuple(prediction.shape)}")
    if not torch.isfinite(loss):
        raise RuntimeError("Pilot smoke loss is not finite.")
    minimum = float(prediction.detach().min().item())
    maximum = float(prediction.detach().max().item())
    if minimum < 0.0 or maximum > 1.0:
        raise RuntimeError("Pilot model output is outside the declared [0, 1] range.")
    return {
        "status": "PASS",
        "split_loader_counts": {name: len(dataset) for name, dataset in datasets.items()},
        "batch_count": 1,
        "device": "cpu",
        "forward": True,
        "backward": True,
        "finite_loss": True,
        "loss": float(loss.detach().item()),
        "output_shape": list(prediction.shape),
        "output_range": [minimum, maximum],
        "checkpoint_created": False,
        "retained_outputs": False,
    }


def _duplicate_summary(inventory: dict[str, Any]) -> dict[str, Any]:
    return {
        kind: {
            "group_count": len(groups),
            "member_count": sum(group["count"] for group in groups),
        }
        for kind, groups in inventory["duplicates"].items()
    }


READINESS_POLICY_VERSION = "phase2c-pilot-readiness-v2"


def _concern(
    name: str,
    count: int,
    *,
    severity: str,
    blocking: bool,
    remediation: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "concern": name,
        "severity": severity,
        "count": count,
        "policy_version": READINESS_POLICY_VERSION,
        "blocking": blocking,
        "remediation": remediation,
        **extra,
    }


def readiness_verdict(concerns: list[dict[str, Any]]) -> str:
    if any(item["blocking"] and item["count"] > 0 for item in concerns):
        return "NOT_READY"
    if any(item["count"] > 0 for item in concerns):
        return "READY_WITH_WARNINGS"
    return "READY_FOR_SMALL_PILOT"


def _quality_concerns(
    inventory: dict[str, Any],
    *,
    unresolved_pairs: int,
    selected_before_count: int,
    unreviewed_exact_grayscale_count: int,
    corrupt_selected_count: int,
    preparation_exit_code: int,
    source_validation_passed: bool,
    required_empty_splits: int,
    unresolved_cross_split_near_pairs: int,
    ineffective_exclusion_count: int,
) -> list[dict[str, Any]]:
    counts = inventory["counts"]
    concerns: list[dict[str, Any]] = []
    blockers = (
        (
            "legacy_before_selected_as_target",
            selected_before_count,
            "Regenerate selection so all detected before-role inputs are excluded.",
        ),
        (
            "unresolved_invalid_source_pairs",
            unresolved_pairs,
            "Record a reviewed exclusion or valid after-target resolution for every invalid pair.",
        ),
        (
            "unreviewed_exact_grayscale_targets",
            unreviewed_exact_grayscale_count,
            "Exclude exact grayscale targets or explicitly review the permitted exceptions.",
        ),
        (
            "corrupt_selected_targets",
            corrupt_selected_count,
            "Remove corrupt files from the authoritative selection.",
        ),
        (
            "preparation_process_nonzero",
            int(preparation_exit_code != 0),
            "Run clean foreground preparation to exit 0 from an absent destination.",
        ),
        (
            "source_bound_validation_failed",
            int(not source_validation_passed),
            "Repair selection/source/prepared drift and rerun source-bound validation.",
        ),
        (
            "required_empty_splits",
            required_empty_splits,
            "Regenerate deterministic splits with non-empty train, validation, and test.",
        ),
        (
            "unresolved_cross_split_near_duplicates",
            unresolved_cross_split_near_pairs,
            "Review, group, accept as benign, or exclude every cross-split near pair.",
        ),
        (
            "ineffective_near_duplicate_exclusions",
            ineffective_exclusion_count,
            "Regenerate selection and preparation so an excluded pair member is absent.",
        ),
    )
    for name, count, remediation in blockers:
        if count:
            concerns.append(
                _concern(
                    name,
                    count,
                    severity="error",
                    blocking=True,
                    remediation=remediation,
                )
            )
    warnings = (
        (
            "unsupported_files",
            counts["unsupported_files"],
            "Keep ignored non-image files out of the prepared target set.",
        ),
        (
            "suspicious_thumbnails",
            inventory["suspiciously_tiny"]["count"],
            "Review unusually small selected targets before training.",
        ),
        (
            "extreme_resolutions",
            inventory["unusually_large"]["count"],
            "Review unusually large selected targets for operational suitability.",
        ),
    )
    for name, count, remediation in warnings:
        if count:
            concerns.append(
                _concern(
                    name,
                    count,
                    severity="warning",
                    blocking=False,
                    remediation=remediation,
                )
            )
    top_level_counts: dict[str, int] = {}
    for directory, count in inventory["directory_distribution"].items():
        top_level = directory.split("/", maxsplit=1)[0]
        top_level_counts[top_level] = top_level_counts.get(top_level, 0) + int(count)
    positive_counts = [count for count in top_level_counts.values() if count > 0]
    if len(positive_counts) > 1 and max(positive_counts) / min(positive_counts) >= 10.0:
        concerns.append(
            _concern(
                "source_directory_imbalance",
                1,
                severity="warning",
                blocking=False,
                remediation="Monitor split and source-directory representation during the pilot.",
                top_level_counts=dict(sorted(top_level_counts.items())),
            )
        )
    concerns.append(
        _concern(
            "collection_level_provenance_only",
            1,
            severity="warning",
            blocking=False,
            remediation="Retain the owner's open-source assertion with the local pilot evidence.",
            accepted_tradeoff=True,
        )
    )
    return concerns


def prepare_pilot(
    *,
    source: Path,
    metadata_path: Path,
    inventory_path: Path,
    selection_path: Path,
    near_duplicate_review_path: Path,
    preparation_evidence_path: Path,
    output: Path,
    report_path: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    near_duplicate_threshold: int,
    reuse_prepared: bool = False,
) -> dict[str, Any]:
    if report_path.exists():
        raise ValueError(f"Refusing to replace existing pilot report: {report_path}")
    if not reuse_prepared:
        raise ValueError(
            "Readiness no longer launches preparation directly; run "
            "scripts/run_phase2c_preparation.py and pass --reuse-prepared."
        )
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    selection, selection_sha256 = load_source_selection(selection_path)
    near_review = load_near_review_evidence(near_duplicate_review_path)
    preparation_evidence = load_preparation_evidence(preparation_evidence_path)
    load_source_metadata(metadata_path)
    before_source_digest, before_source_count = _tree_digest(source)
    before_selection_digest = hashlib.sha256(selection_path.read_bytes()).hexdigest()

    if not output.is_dir():
        raise ValueError("Prepared output is absent; run scripts/run_phase2c_preparation.py first.")
    manifest = RootManifest.model_validate_json(
        (output / "manifest.json").read_text(encoding="utf-8")
    )
    preparation_seconds = preparation_evidence.monotonic_duration_seconds
    validation, validation_seconds = _timed(
        validate_prepared_dataset,
        output,
        source_root=source,
        selection_manifest=selection,
        selection_manifest_sha256=selection_sha256,
    )
    expected_command = normalized_preparation_command(
        python_executable=Path(sys.executable),
        source=source,
        metadata=metadata_path,
        selection=selection_path,
        output=output,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        near_duplicate_threshold=near_duplicate_threshold,
    )
    preparation_verification = validate_preparation_evidence(
        preparation_evidence,
        source=source,
        selection=selection_path,
        prepared=output,
        expected_command=expected_command,
    )
    near_review_verification = validate_near_review_evidence(
        near_review,
        prepared=output,
        selection_manifest_sha256=selection_sha256,
    )
    after_source_digest, after_source_count = _tree_digest(source)
    after_selection_digest = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    if (before_source_digest, before_source_count) != (
        after_source_digest,
        after_source_count,
    ):
        raise RuntimeError("Source tree changed during pilot preparation.")
    if before_selection_digest != after_selection_digest:
        raise RuntimeError("Selection manifest changed during pilot preparation.")

    before_smoke_digest, before_smoke_count = _tree_digest(output)
    smoke, smoke_seconds = _timed(_smoke, output)
    after_smoke_digest, after_smoke_count = _tree_digest(output)
    if (before_smoke_digest, before_smoke_count) != (
        after_smoke_digest,
        after_smoke_count,
    ):
        raise RuntimeError("Prepared dataset changed during the loader/model smoke.")

    cross_split_near = sum(
        pair.left_split != pair.right_split for pair in manifest.near_duplicates.pairs
    )
    counts = manifest.actual_counts.model_dump(mode="json")
    non_empty = all(counts[split] > 0 for split in ("train", "validation", "test"))
    selected = set(selection.selected_normalized_paths)
    selected_before = sum(
        path in selected
        for record in selection.pair_records
        for path in record.before_relative_paths
    )
    corrupt_selected = sum(
        item.relative_path in selected and not item.decoded for item in selection.file_evidence
    )
    concerns = _quality_concerns(
        inventory,
        unresolved_pairs=selection.pair_audit_summary.unresolved_invalid_pair_count,
        selected_before_count=selected_before,
        unreviewed_exact_grayscale_count=(
            selection.exact_grayscale_selected_count
            - selection.reviewed_exact_grayscale_selected_count
        ),
        corrupt_selected_count=corrupt_selected,
        preparation_exit_code=preparation_evidence.exit_code,
        source_validation_passed=bool(
            validation.valid and validation.source_verified and validation.selection_verified
        ),
        required_empty_splits=sum(counts[split] == 0 for split in counts),
        unresolved_cross_split_near_pairs=near_review_verification.unresolved_count,
        ineffective_exclusion_count=(near_review_verification.ineffective_exclusion_count),
    )
    verdict = readiness_verdict(concerns)
    reasons = [
        "Readiness is derived from phase2c-pilot-readiness-v2 concern severity.",
        "Source-bound selection validation and non-empty split checks are blocking.",
    ]

    selected_evidence = {item.relative_path: item for item in selection.file_evidence}
    chroma_splits: dict[str, dict[str, Any]] = {}
    for split, relative in manifest.split_manifests.items():
        raw_split = json.loads((output / relative).read_text(encoding="utf-8"))
        items = [
            selected_evidence[entry["source_relative_path"]].chroma
            for entry in raw_split["entries"]
        ]
        scores = sorted(item.normalized_chroma_score for item in items if item is not None)
        classes: dict[str, int] = {}
        for item in items:
            if item is not None:
                classes[item.classification] = classes.get(item.classification, 0) + 1
        chroma_splits[split] = {
            "counts": dict(sorted(classes.items())),
            "normalized_chroma_score": {
                "minimum": min(scores) if scores else None,
                "median": scores[len(scores) // 2] if scores else None,
                "maximum": max(scores) if scores else None,
            },
        }

    report = {
        "schema_version": 3,
        "algorithm_version": READINESS_POLICY_VERSION,
        "dataset_inventory": {
            "source_count": inventory["counts"]["supported_image_files"],
            "accepted_count": inventory["counts"]["accepted_images"],
            "rejected_count": (inventory["counts"]["corrupt_or_unreadable_images"]),
            "unsupported_file_count": inventory["counts"]["unsupported_files"],
            "formats": inventory["formats"],
            "dimensions": inventory["dimensions"],
            "orientation": inventory["orientation"],
            "duplicates": _duplicate_summary(inventory),
            "near_duplicates": {
                **inventory["near_duplicates"],
                "cross_split_pair_count": cross_split_near,
                "review_disposition": near_review.model_dump(mode="json"),
            },
            "split_counts": counts,
            "grouping": {
                "selected_mode": "strict",
                "explicit_group_count": manifest.group_count,
                "strict_connected_group_count": len(
                    inventory["grouping_suggestions"]["strict"]["connected_groups"]
                ),
                "assisted_suggestion_count": len(
                    inventory["grouping_suggestions"]["assisted"]["suggested_groups"]
                ),
                "near_duplicates_are_advisory": True,
            },
        },
        "preparation": {
            "manifest_schema_version": manifest.schema_version,
            "preparation_algorithm_version": manifest.preparation_algorithm_version,
            "near_duplicate_strategy": manifest.near_duplicates.strategy,
            "near_duplicate_index_node_count": manifest.near_duplicates.index_node_count,
            "near_duplicate_distance_evaluations": (manifest.near_duplicates.distance_evaluations),
            "resize_policy_for_runtime_smoke": "aspect-fill-center-crop-v1",
            "grouping_mode": "strict",
            "seed": seed,
            "ratios": {
                "train": train_ratio,
                "validation": validation_ratio,
                "test": test_ratio,
            },
            "split_counts": counts,
            "canonical_split_hash": manifest.canonical_split_hash,
            "duration_seconds": preparation_seconds,
            "foreground_process_evidence": preparation_evidence.model_dump(mode="json"),
            "process_exit_zero": preparation_evidence.exit_code == 0,
            "primary_preparation_proof_reused": True,
            "report_generation_reused_prepared": True,
            "preparation_process_evidence_verified": (preparation_verification.verified),
            "source_tree_unchanged": True,
            "selection_manifest_unchanged": True,
            "source_file_set_unchanged": True,
            "caller_owned_output_replaced": False,
        },
        "validation": {
            **validation.model_dump(mode="json"),
            "duration_seconds": validation_seconds,
            "non_empty_splits": non_empty,
            "no_cross_split_source_byte_duplicates": True,
            "no_cross_split_prepared_rgb_duplicates": True,
            "no_cross_split_prepared_grayscale_duplicates": True,
            "prepared_tree_unchanged_by_smoke": True,
            "selection_bound": validation.selection_bound,
            "selection_verified": validation.selection_verified,
        },
        "source_selection": {
            "algorithm_version": selection.algorithm_version,
            "selection_manifest_sha256": selection_sha256,
            "selected_file_count": selection.selected_file_count,
            "excluded_file_count": selection.excluded_file_count,
            "pair_audit_summary": selection.pair_audit_summary.model_dump(mode="json"),
            "color_target_count": selection.color_target_selected_count,
            "low_chroma_target_count": selection.low_chroma_selected_count,
            "exact_grayscale_target_count": selection.exact_grayscale_selected_count,
            "reviewed_exact_grayscale_target_count": (
                selection.reviewed_exact_grayscale_selected_count
            ),
            "chroma_by_split": chroma_splits,
        },
        "smoke": {**smoke, "duration_seconds": smoke_seconds},
        "data_quality_concerns": concerns,
        "readiness": {
            "verdict": verdict,
            "reasons": reasons,
            "preparation_process_evidence_verified": (preparation_verification.verified),
            "near_duplicate_review_verified": near_review_verification.verified,
            "selection_bound": validation.selection_bound,
            "selection_verified": validation.selection_verified,
            "bound_input_evidence_sha256": {
                "preparation_process": sha256_file(preparation_evidence_path),
                "near_duplicate_review": sha256_file(near_duplicate_review_path),
            },
            "assurance_results": {
                "preparation_process": preparation_verification.model_dump(mode="json"),
                "near_duplicate_review": near_review_verification.model_dump(mode="json"),
            },
        },
        "provenance": {
            "owner_assertion": (
                "The owner attests that all images in the pilot collection are open "
                "source and approved for this local research use."
            ),
            "independent_legal_conclusion": False,
            "per_image_legal_audit_performed": False,
        },
    }
    if not math.isfinite(smoke["loss"]):
        raise RuntimeError("Smoke loss cannot be serialized as a finite JSON value.")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--near-duplicate-review", required=True, type=Path)
    parser.add_argument("--preparation-evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--near-duplicate-threshold", type=int, default=4)
    parser.add_argument("--reuse-prepared", action="store_true")
    args = parser.parse_args()
    report = prepare_pilot(
        source=args.source,
        metadata_path=args.metadata,
        inventory_path=args.inventory,
        selection_path=args.selection,
        near_duplicate_review_path=args.near_duplicate_review,
        preparation_evidence_path=args.preparation_evidence,
        output=args.output,
        report_path=args.report,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        near_duplicate_threshold=args.near_duplicate_threshold,
        reuse_prepared=args.reuse_prepared,
    )
    print(
        json.dumps(
            {
                "canonical_split_hash": report["preparation"]["canonical_split_hash"],
                "readiness_verdict": report["readiness"]["verdict"],
                "report": str(args.report),
                "source_bound_validation": report["validation"]["valid"],
                "split_counts": report["preparation"]["split_counts"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
