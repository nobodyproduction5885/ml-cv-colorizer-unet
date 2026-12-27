from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from image_colorizer.data_preparation.canonical import (
    canonical_json_bytes,
    sha256_bytes,
    write_canonical_json,
)
from image_colorizer.data_preparation.pilot_evidence import (
    NearDuplicateReviewEvidenceV2,
    Phase2CPreparationProcessEvidenceV1,
    PilotEvidenceError,
    build_near_review_evidence,
    finalize_preparation_evidence,
    load_near_review_evidence,
    near_review_exclusion_is_effective,
    normalized_preparation_command,
    output_path_identity,
    tree_snapshot,
    validate_near_review_evidence,
    write_evidence,
)
from image_colorizer.data_preparation.preparation import prepare_dataset
from image_colorizer.data_preparation.schemas import RootManifest, SourceMetadata
from image_colorizer.data_preparation.source_selection import (
    create_source_selection,
    load_source_selection,
    write_source_selection,
)
from image_colorizer.data_preparation.validation import validate_prepared_dataset
from scripts.inspect_local_dataset import inspect_dataset
from scripts.prepare_phase2c_pilot import prepare_pilot, readiness_verdict
from scripts.review_near_duplicates import _load_decisions, review_near_duplicates
from scripts.run_phase2c_preparation import run_phase2c_preparation


def _write_collection(root: Path, count: int = 8) -> None:
    root.mkdir()
    for index in range(count):
        image = Image.new(
            "RGB",
            (7 + index, 11 + (index % 3)),
            (index * 23, index * 17, index * 31),
        )
        image.putpixel((index % image.width, index % image.height), (255, 127, index))
        image.save(root / f"sequence-{index:03d}.png")
    (root / "notes.txt").write_text("operator notes", encoding="utf-8")
    (root / "broken.jpg").write_bytes(b"not an image")


def _metadata(path: Path) -> None:
    metadata = SourceMetadata(
        source_name="owner-open-source-colorization-collection",
        source_version="phase2c-pilot-v1",
        source_reference="owner-supplied open-source collection",
        license="OPEN-SOURCE-MIXED",
        license_reference="Owner attests this collection is open source.",
        retrieval_date=date(2026, 7, 28),
        preprocessing_version="prepared-rgb-v1",
        notes="Collection-level operator assertion only.",
        source_to_group_mapping={},
    )
    path.write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_process_evidence(
    *,
    source: Path,
    metadata: Path,
    selection: Path,
    prepared: Path,
    output: Path,
) -> None:
    selection_manifest, selection_sha = load_source_selection(selection)
    validation = validate_prepared_dataset(
        prepared,
        source_root=source,
        selection_manifest=selection_manifest,
        selection_manifest_sha256=selection_sha,
    )
    manifest_bytes = (prepared / "manifest.json").read_bytes()
    manifest = RootManifest.model_validate_json(manifest_bytes)
    started = datetime(2026, 7, 28, tzinfo=UTC)
    evidence = Phase2CPreparationProcessEvidenceV1(
        normalized_command=normalized_preparation_command(
            python_executable=Path(sys.executable),
            source=source,
            metadata=metadata,
            selection=selection,
            output=prepared,
            seed=2026,
            train_ratio=0.8,
            validation_ratio=0.1,
            test_ratio=0.1,
            near_duplicate_threshold=4,
        ),
        source_before=tree_snapshot(source),
        source_after=tree_snapshot(source),
        selection_manifest_sha256_before=selection_sha,
        selection_manifest_sha256_after=selection_sha,
        output_path_identity=output_path_identity(prepared),
        destination_initially_absent=True,
        started_at_utc=started,
        ended_at_utc=started + timedelta(seconds=1),
        monotonic_duration_seconds=1.0,
        exit_code=0,
        process_scan_succeeded=True,
        surviving_matching_process_ids=[],
        no_surviving_matching_child_process=True,
        prepared_root_manifest_sha256=sha256_bytes(manifest_bytes),
        canonical_split_hash=manifest.canonical_split_hash,
        prepared_file_count=tree_snapshot(prepared).file_count,
        source_bound_validation_exit_code=0,
        source_bound_validation_result=validation,
        evidence_sha256="0" * 64,
    )
    write_evidence(output, finalize_preparation_evidence(evidence))


def _build_pilot_case(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    _write_collection(source)
    metadata = root / "metadata.json"
    _metadata(metadata)
    inventory_path = root / "inventory.json"
    inventory_path.write_text(
        json.dumps(inspect_dataset(source)),
        encoding="utf-8",
    )
    output = root / "prepared"
    selection_path = root / "selection.json"
    write_source_selection(selection_path, create_source_selection(source))
    selection, selection_sha = load_source_selection(selection_path)
    source_metadata = SourceMetadata.model_validate_json(metadata.read_text(encoding="utf-8"))
    prepare_dataset(
        source_root=source,
        metadata=source_metadata,
        output_root=output,
        seed=2026,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
        near_duplicate_threshold=4,
        selection_manifest=selection,
        selection_manifest_sha256=selection_sha,
    )
    preliminary_review = review_near_duplicates(
        output,
        json_output=root / "near-review-preliminary.json",
        csv_output=root / "near-review-preliminary.csv",
        contact_sheets=root / "contact-sheets-preliminary",
    )
    decisions_path = root / "near-decisions.json"
    decisions_path.write_text(
        json.dumps(
            {
                "pair_dispositions": {
                    row["pair_key"]: "ACCEPTED_BENIGN"
                    for row in preliminary_review["dispositions"]
                    if row["disposition"] == "UNRESOLVED"
                }
            }
        ),
        encoding="utf-8",
    )
    near_review_path = root / "near-review.json"
    review_near_duplicates(
        output,
        decisions_path=decisions_path,
        json_output=near_review_path,
        csv_output=root / "near-review.csv",
        contact_sheets=root / "contact-sheets",
    )
    preparation_evidence_path = root / "preparation-evidence.json"
    _write_process_evidence(
        source=source,
        metadata=metadata,
        selection=selection_path,
        prepared=output,
        output=preparation_evidence_path,
    )
    return {
        "source": source,
        "metadata_path": metadata,
        "inventory_path": inventory_path,
        "selection_path": selection_path,
        "near_duplicate_review_path": near_review_path,
        "preparation_evidence_path": preparation_evidence_path,
        "output": output,
        "seed": 2026,
        "train_ratio": 0.8,
        "validation_ratio": 0.1,
        "test_ratio": 0.1,
        "near_duplicate_threshold": 4,
        "reuse_prepared": True,
    }


def _build_grouped_near_review(
    root: Path,
) -> tuple[Path, str, NearDuplicateReviewEvidenceV2]:
    root.mkdir(parents=True)
    source = root / "source"
    _write_collection(source)
    selection_path = root / "selection.json"
    selection = create_source_selection(
        source,
        reviewed_group_mapping={
            "sequence-000.png": "shared-artwork",
            "sequence-001.png": "shared-artwork",
        },
    )
    write_source_selection(selection_path, selection)
    selection, selection_sha = load_source_selection(selection_path)
    metadata_path = root / "metadata.json"
    _metadata(metadata_path)
    prepared = root / "prepared"
    prepare_dataset(
        source_root=source,
        metadata=SourceMetadata.model_validate_json(metadata_path.read_bytes()),
        output_root=prepared,
        seed=2026,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
        near_duplicate_threshold=4,
        selection_manifest=selection,
        selection_manifest_sha256=selection_sha,
    )
    evidence = build_near_review_evidence(
        prepared=prepared,
        selection_manifest_sha256=selection_sha,
        decisions={},
    )
    return prepared, selection_sha, evidence


def _rewrite_evidence(
    source: Path,
    destination: Path,
    mutate: Callable[[dict[str, Any]], None],
    *,
    rehash: bool,
) -> None:
    raw = json.loads(source.read_text(encoding="utf-8"))
    mutate(raw)
    if rehash:
        identity = dict(raw)
        identity.pop("evidence_sha256", None)
        raw["evidence_sha256"] = sha256_bytes(canonical_json_bytes(identity))
    write_canonical_json(destination, raw)


def _refresh_near_summaries(raw: dict[str, Any]) -> None:
    dispositions = raw["dispositions"]
    raw["pair_keys"] = [item["pair_key"] for item in dispositions]
    counts = Counter(item["disposition"] for item in dispositions)
    raw["counts_by_disposition"] = {
        key: counts[key]
        for key in (
            "SAME_SPLIT",
            "GROUPED",
            "ACCEPTED_BENIGN",
            "EXCLUDE_FROM_PILOT",
            "UNRESOLVED",
        )
    }
    distances = Counter(str(item["hamming_distance"]) for item in dispositions)
    raw["counts_by_hamming_distance"] = dict(
        sorted(distances.items(), key=lambda item: int(item[0]))
    )
    raw["cross_split_count"] = sum(item["cross_split"] for item in dispositions)
    raw["unresolved_count"] = counts["UNRESOLVED"]


def test_inventory_records_quality_collisions_and_grouping_without_mutation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _write_collection(source)
    before = {
        path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()
    }
    inventory = inspect_dataset(source, near_duplicate_threshold=2)
    after = {
        path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()
    }
    assert before == after
    assert inventory["counts"] == {
        "total_files_discovered": 10,
        "supported_image_files": 9,
        "accepted_images": 8,
        "unsupported_files": 1,
        "corrupt_or_unreadable_images": 1,
    }
    assert inventory["near_duplicates"]["strategy"] == "exact-dhash-bktree-v1"
    assert inventory["grouping_suggestions"]["default_mode"] == "strict"
    assert inventory["grouping_suggestions"][
        "near_duplicates_are_not_automatically_identity_groups"
    ]
    assert inventory["grouping_suggestions"]["assisted"]["suggested_groups"]


def test_foreground_preparation_runner_writes_bound_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_collection(source, count=4)
    metadata = tmp_path / "metadata.json"
    _metadata(metadata)
    selection_path = tmp_path / "selection.json"
    write_source_selection(selection_path, create_source_selection(source))
    prepared = tmp_path / "prepared"
    evidence_path = tmp_path / "preparation-evidence.json"

    evidence = run_phase2c_preparation(
        source=source,
        metadata=metadata,
        selection=selection_path,
        output=prepared,
        evidence_output=evidence_path,
        seed=3,
        train_ratio=0.5,
        validation_ratio=0.25,
        test_ratio=0.25,
        near_duplicate_threshold=4,
    )

    assert evidence_path.is_file()
    assert evidence.exit_code == 0
    assert evidence.destination_initially_absent is True
    assert evidence.no_surviving_matching_child_process is True
    assert evidence.source_bound_validation_exit_code == 0
    assert evidence.source_bound_validation_result.source_verified is True
    assert evidence.source_bound_validation_result.selection_verified is True


def test_end_to_end_pilot_report_and_smoke(tmp_path: Path) -> None:
    case = _build_pilot_case(tmp_path)
    report_path = tmp_path / "readiness.json"
    report = prepare_pilot(
        report_path=report_path,
        **case,
    )

    assert report_path.is_file()
    assert report["validation"]["valid"]
    assert report["validation"]["source_verified"]
    assert report["validation"]["non_empty_splits"]
    assert report["preparation"]["source_tree_unchanged"]
    assert report["smoke"]["status"] == "PASS"
    assert report["smoke"]["checkpoint_created"] is False
    assert report["readiness"]["verdict"] == "READY_WITH_WARNINGS"
    assert report["readiness"]["preparation_process_evidence_verified"] is True
    assert report["readiness"]["near_duplicate_review_verified"] is True
    assert report["readiness"]["selection_bound"] is True
    assert report["readiness"]["selection_verified"] is True


def test_preparation_evidence_tampering_is_rejected(tmp_path: Path) -> None:
    case = _build_pilot_case(tmp_path / "case")
    original = case["preparation_evidence_path"]

    def false_process_result(raw: dict[str, Any]) -> None:
        raw["process_scan_succeeded"] = False
        raw["no_surviving_matching_child_process"] = False

    mutations: list[tuple[str, Callable[[dict[str, Any]], None], bool]] = [
        ("exit", lambda raw: raw.__setitem__("exit_code", 1), False),
        (
            "duration",
            lambda raw: raw.__setitem__("monotonic_duration_seconds", 2.0),
            False,
        ),
        (
            "source",
            lambda raw: raw["source_before"].__setitem__("tree_digest", "0" * 64),
            True,
        ),
        (
            "selection",
            lambda raw: raw.__setitem__("selection_manifest_sha256_before", "0" * 64),
            True,
        ),
        (
            "manifest",
            lambda raw: raw.__setitem__("prepared_root_manifest_sha256", "0" * 64),
            True,
        ),
        (
            "split",
            lambda raw: raw.__setitem__("canonical_split_hash", "0" * 64),
            True,
        ),
        ("surviving", false_process_result, True),
    ]
    for name, mutate, rehash in mutations:
        tampered = tmp_path / f"preparation-{name}.json"
        _rewrite_evidence(original, tampered, mutate, rehash=rehash)
        with pytest.raises(PilotEvidenceError):
            prepare_pilot(
                **{
                    **case,
                    "preparation_evidence_path": tampered,
                    "report_path": tmp_path / f"report-{name}.json",
                }
            )


def test_near_review_tampering_is_rejected(tmp_path: Path) -> None:
    case = _build_pilot_case(tmp_path / "case")
    original = case["near_duplicate_review_path"]
    original_raw = json.loads(original.read_text(encoding="utf-8"))
    assert original_raw["dispositions"]

    def unknown_pair(raw: dict[str, Any]) -> None:
        item = raw["dispositions"][0]
        item["left_source_id"] = "unknown-a"
        item["right_source_id"] = "unknown-b"
        item["pair_key"] = "unknown-a|unknown-b"
        _refresh_near_summaries(raw)

    def missing_pair(raw: dict[str, Any]) -> None:
        raw["dispositions"].pop()
        _refresh_near_summaries(raw)

    def changed_distance(raw: dict[str, Any]) -> None:
        item = raw["dispositions"][0]
        item["hamming_distance"] = (
            item["hamming_distance"] + 1 if item["hamming_distance"] < 64 else 63
        )
        _refresh_near_summaries(raw)

    def changed_split(raw: dict[str, Any]) -> None:
        item = raw["dispositions"][0]
        item["left_split"] = "validation" if item["left_split"] != "validation" else "test"
        item["cross_split"] = item["left_split"] != item["right_split"]
        _refresh_near_summaries(raw)

    def duplicate_pair(raw: dict[str, Any]) -> None:
        raw["dispositions"].append(dict(raw["dispositions"][0]))
        _refresh_near_summaries(raw)

    def edited_unresolved(raw: dict[str, Any]) -> None:
        raw["unresolved_count"] += 1

    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("unknown", unknown_pair),
        ("missing", missing_pair),
        ("distance", changed_distance),
        ("split", changed_split),
        ("duplicate", duplicate_pair),
        ("unresolved", edited_unresolved),
        (
            "manifest",
            lambda raw: raw.__setitem__("prepared_root_manifest_sha256", "0" * 64),
        ),
        (
            "selection",
            lambda raw: raw.__setitem__("selection_manifest_sha256", "0" * 64),
        ),
        (
            "split-hash",
            lambda raw: raw.__setitem__("canonical_split_hash", "0" * 64),
        ),
        (
            "threshold",
            lambda raw: raw.__setitem__("threshold", min(16, int(raw["threshold"]) + 1)),
        ),
    ]
    for name, mutate in mutations:
        tampered = tmp_path / f"near-{name}.json"
        _rewrite_evidence(original, tampered, mutate, rehash=True)
        with pytest.raises(PilotEvidenceError):
            prepare_pilot(
                **{
                    **case,
                    "near_duplicate_review_path": tampered,
                    "report_path": tmp_path / f"near-report-{name}.json",
                }
            )


def test_derived_disposition_semantics_reject_coordinated_rehashes(
    tmp_path: Path,
) -> None:
    case = _build_pilot_case(tmp_path / "case")
    original = case["near_duplicate_review_path"]
    raw = json.loads(original.read_text(encoding="utf-8"))
    cross_split = next(item for item in raw["dispositions"] if item["cross_split"])
    same_split = next(
        item
        for item in raw["dispositions"]
        if not item["cross_split"] and item["disposition"] == "SAME_SPLIT"
    )

    mutations = {
        "cross-as-same": (
            cross_split["pair_key"],
            "SAME_SPLIT",
            "Cross-split pair cannot be SAME_SPLIT",
        ),
        "cross-as-grouped": (
            cross_split["pair_key"],
            "GROUPED",
            "lacks a legitimate grouping identity",
        ),
        "same-as-grouped": (
            same_split["pair_key"],
            "GROUPED",
            "lacks a legitimate grouping identity",
        ),
    }
    for name, (pair_key, disposition, error) in mutations.items():
        tampered = tmp_path / f"{name}.json"

        def mutate(
            evidence: dict[str, Any],
            *,
            target: str = pair_key,
            replacement: str = disposition,
        ) -> None:
            item = next(row for row in evidence["dispositions"] if row["pair_key"] == target)
            item["disposition"] = replacement
            _refresh_near_summaries(evidence)

        _rewrite_evidence(original, tampered, mutate, rehash=True)
        with pytest.raises(PilotEvidenceError, match=error):
            prepare_pilot(
                **{
                    **case,
                    "near_duplicate_review_path": tampered,
                    "report_path": tmp_path / f"{name}-report.json",
                }
            )


@pytest.mark.parametrize("automatic", ["SAME_SPLIT", "GROUPED"])
def test_manual_decisions_reject_automatic_dispositions(
    tmp_path: Path,
    automatic: str,
) -> None:
    decisions = tmp_path / f"{automatic.casefold()}.json"
    decisions.write_text(
        json.dumps({"pair_dispositions": {"left|right": automatic}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SAME_SPLIT and GROUPED are derived"):
        _load_decisions(decisions)


def test_legitimate_derived_and_manual_dispositions(
    tmp_path: Path,
) -> None:
    grouped_prepared, grouped_selection_sha, grouped_evidence = _build_grouped_near_review(
        tmp_path / "grouped"
    )
    assert any(item.disposition == "GROUPED" for item in grouped_evidence.dispositions)
    grouped_verification = validate_near_review_evidence(
        grouped_evidence,
        prepared=grouped_prepared,
        selection_manifest_sha256=grouped_selection_sha,
    )
    assert grouped_verification.verified is True

    case = _build_pilot_case(tmp_path / "ordinary")
    ordinary_evidence = load_near_review_evidence(case["near_duplicate_review_path"])
    _, ordinary_selection_sha = load_source_selection(case["selection_path"])
    assert any(
        item.disposition == "SAME_SPLIT" and not item.cross_split
        for item in ordinary_evidence.dispositions
    )
    assert any(
        item.disposition == "ACCEPTED_BENIGN" and item.cross_split
        for item in ordinary_evidence.dispositions
    )
    ordinary_verification = validate_near_review_evidence(
        ordinary_evidence,
        prepared=case["output"],
        selection_manifest_sha256=ordinary_selection_sha,
    )
    assert ordinary_verification.verified is True

    excluded_record = ordinary_evidence.dispositions[0].model_copy(
        update={"disposition": "EXCLUDE_FROM_PILOT"}
    )
    prepared_ids = {item.left_source_id for item in ordinary_evidence.dispositions} | {
        item.right_source_id for item in ordinary_evidence.dispositions
    }
    prepared_ids.remove(excluded_record.left_source_id)
    assert near_review_exclusion_is_effective(excluded_record, prepared_ids) is True


def test_ineffective_exclusion_forces_not_ready(tmp_path: Path) -> None:
    case = _build_pilot_case(tmp_path / "case")
    tampered = tmp_path / "near-exclusion.json"

    def exclude_present_pair(raw: dict[str, Any]) -> None:
        raw["dispositions"][0]["disposition"] = "EXCLUDE_FROM_PILOT"
        _refresh_near_summaries(raw)

    _rewrite_evidence(
        case["near_duplicate_review_path"],
        tampered,
        exclude_present_pair,
        rehash=True,
    )
    report = prepare_pilot(
        **{
            **case,
            "near_duplicate_review_path": tampered,
            "report_path": tmp_path / "exclusion-readiness.json",
        }
    )

    assert report["readiness"]["verdict"] == "NOT_READY"
    blocker = next(
        item
        for item in report["data_quality_concerns"]
        if item["concern"] == "ineffective_near_duplicate_exclusions"
    )
    assert blocker["blocking"] is True
    assert blocker["count"] == 1


def test_readiness_severity_drives_verdict() -> None:
    warning = {
        "concern": "warning",
        "severity": "warning",
        "count": 1,
        "policy_version": "phase2c-pilot-readiness-v2",
        "blocking": False,
        "remediation": "Review.",
    }
    blocker = {**warning, "concern": "blocker", "severity": "error", "blocking": True}

    assert readiness_verdict([]) == "READY_FOR_SMALL_PILOT"
    assert readiness_verdict([warning]) == "READY_WITH_WARNINGS"
    assert readiness_verdict([warning, blocker]) == "NOT_READY"
