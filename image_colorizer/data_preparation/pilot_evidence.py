"""Strict bound evidence contracts for the local Phase 2C pilot."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from .canonical import canonical_json_bytes, sha256_bytes, sha256_file, write_canonical_json
from .near_duplicate_index import exact_dhash_bktree_search
from .schemas import (
    ManifestEntry,
    RootManifest,
    SplitManifest,
    SplitName,
    ValidationSummary,
)

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NearDuplicateDisposition = Literal[
    "SAME_SPLIT",
    "GROUPED",
    "ACCEPTED_BENIGN",
    "EXCLUDE_FROM_PILOT",
    "UNRESOLVED",
]
ManualNearDuplicateDisposition = Literal[
    "ACCEPTED_BENIGN",
    "EXCLUDE_FROM_PILOT",
    "UNRESOLVED",
]
DISPOSITIONS: tuple[NearDuplicateDisposition, ...] = (
    "SAME_SPLIT",
    "GROUPED",
    "ACCEPTED_BENIGN",
    "EXCLUDE_FROM_PILOT",
    "UNRESOLVED",
)
PREPARATION_EVIDENCE_ALGORITHM = "phase2c-preparation-process-evidence-v1"
NEAR_REVIEW_POLICY_VERSION = "phase2c-near-duplicate-review-v2"
MANUAL_DISPOSITIONS: tuple[ManualNearDuplicateDisposition, ...] = (
    "ACCEPTED_BENIGN",
    "EXCLUDE_FROM_PILOT",
    "UNRESOLVED",
)


class PilotEvidenceError(RuntimeError):
    """Raised when bound pilot evidence is invalid or does not match current data."""


class TreeSnapshot(BaseModel):
    """Content-addressed path-independent tree snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    file_count: int = Field(ge=0)
    tree_digest: Sha256


class Phase2CPreparationProcessEvidenceV1(BaseModel):
    """Foreground preparation execution and resulting prepared-data bindings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    algorithm_version: Literal["phase2c-preparation-process-evidence-v1"] = (
        "phase2c-preparation-process-evidence-v1"
    )
    normalized_command: list[NonBlankString] = Field(min_length=2)
    source_before: TreeSnapshot
    source_after: TreeSnapshot
    selection_manifest_sha256_before: Sha256
    selection_manifest_sha256_after: Sha256
    output_path_identity: Sha256
    destination_initially_absent: bool
    started_at_utc: datetime
    ended_at_utc: datetime
    monotonic_duration_seconds: float = Field(ge=0.0)
    exit_code: int
    process_scan_succeeded: bool
    surviving_matching_process_ids: list[int]
    no_surviving_matching_child_process: bool
    prepared_root_manifest_sha256: Sha256
    canonical_split_hash: Sha256
    prepared_file_count: int = Field(ge=1)
    source_bound_validation_exit_code: int
    source_bound_validation_result: ValidationSummary
    evidence_sha256: Sha256

    @field_validator("started_at_utc", "ended_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
            raise ValueError("Preparation evidence timestamps must be UTC.")
        return value

    @model_validator(mode="after")
    def validate_process_facts(self) -> Self:
        if self.ended_at_utc < self.started_at_utc:
            raise ValueError("Preparation evidence end time precedes start time.")
        if self.source_before != self.source_after:
            raise ValueError("Source tree changed during preparation.")
        if self.selection_manifest_sha256_before != self.selection_manifest_sha256_after:
            raise ValueError("Selection manifest changed during preparation.")
        if self.no_surviving_matching_child_process != (
            self.process_scan_succeeded and not self.surviving_matching_process_ids
        ):
            raise ValueError("Surviving-process result is internally inconsistent.")
        if self.source_bound_validation_result.selection_bound is not True:
            raise ValueError("Source-bound validation result must be selection-bound.")
        if self.source_bound_validation_result.selection_verified is not True:
            raise ValueError("Source-bound validation result must verify selection.")
        if self.source_bound_validation_result.source_verified is not True:
            raise ValueError("Source-bound validation result must verify source.")
        return self


class NearDuplicateDispositionRecord(BaseModel):
    """One exact disposition bound to a canonical current prepared pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pair_key: NonBlankString
    left_source_id: NonBlankString
    right_source_id: NonBlankString
    left_split: SplitName
    right_split: SplitName
    hamming_distance: int = Field(ge=0, le=64)
    cross_split: bool
    disposition: NearDuplicateDisposition

    @model_validator(mode="after")
    def validate_canonical_pair(self) -> Self:
        expected_left, expected_right = sorted((self.left_source_id, self.right_source_id))
        if (self.left_source_id, self.right_source_id) != (
            expected_left,
            expected_right,
        ):
            raise ValueError("Near-duplicate source IDs must be canonically ordered.")
        if self.pair_key != f"{expected_left}|{expected_right}":
            raise ValueError("Near-duplicate pair_key is not canonical.")
        if self.cross_split != (self.left_split != self.right_split):
            raise ValueError("Near-duplicate cross_split is inconsistent.")
        return self


class NearDuplicateReviewEvidenceV2(BaseModel):
    """Complete decisions bound to the exact current prepared near-pair set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    policy_version: Literal["phase2c-near-duplicate-review-v2"] = "phase2c-near-duplicate-review-v2"
    prepared_root_manifest_sha256: Sha256
    canonical_split_hash: Sha256
    selection_manifest_sha256: Sha256
    near_duplicate_algorithm: Literal["pillow-dhash-9x8-l-v1"]
    search_strategy: Literal["exact-dhash-bktree-v1"]
    threshold: int = Field(ge=0, le=16)
    pair_set_sha256: Sha256
    pair_keys: list[NonBlankString]
    dispositions: list[NearDuplicateDispositionRecord]
    counts_by_disposition: dict[NearDuplicateDisposition, int]
    counts_by_hamming_distance: dict[str, int]
    cross_split_count: int = Field(ge=0)
    unresolved_count: int = Field(ge=0)
    evidence_sha256: Sha256

    @model_validator(mode="after")
    def validate_summaries(self) -> Self:
        observed_keys = [item.pair_key for item in self.dispositions]
        if self.pair_keys != sorted(self.pair_keys):
            raise ValueError("Near-duplicate pair_keys must be sorted.")
        if len(set(self.pair_keys)) != len(self.pair_keys):
            raise ValueError("Near-duplicate pair_keys contain duplicates.")
        if observed_keys != self.pair_keys:
            raise ValueError(
                "Near-duplicate dispositions must contain exactly one sorted record per pair."
            )
        counts = Counter(item.disposition for item in self.dispositions)
        expected_counts = {key: counts[key] for key in DISPOSITIONS}
        if self.counts_by_disposition != expected_counts:
            raise ValueError("Near-duplicate disposition counts are incorrect.")
        distance_counts = Counter(str(item.hamming_distance) for item in self.dispositions)
        expected_distances = dict(sorted(distance_counts.items(), key=lambda item: int(item[0])))
        if self.counts_by_hamming_distance != expected_distances:
            raise ValueError("Near-duplicate Hamming-distance counts are incorrect.")
        if self.cross_split_count != sum(item.cross_split for item in self.dispositions):
            raise ValueError("Near-duplicate cross-split count is incorrect.")
        if self.unresolved_count != counts["UNRESOLVED"]:
            raise ValueError("Near-duplicate unresolved count is incorrect.")
        return self


class PreparationEvidenceVerification(BaseModel):
    """Independently derived readiness assurance for process evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verified: Literal[True] = True
    source_snapshot_verified: Literal[True] = True
    selection_manifest_verified: Literal[True] = True
    prepared_manifest_verified: Literal[True] = True
    canonical_split_verified: Literal[True] = True
    prepared_file_count_verified: Literal[True] = True
    source_bound_validation_verified: Literal[True] = True


class NearDuplicateReviewVerification(BaseModel):
    """Independently derived readiness assurance for near-review evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verified: Literal[True] = True
    pair_set_verified: Literal[True] = True
    disposition_counts_verified: Literal[True] = True
    unresolved_count: int = Field(ge=0)
    cross_split_count: int = Field(ge=0)
    ineffective_exclusion_count: int = Field(ge=0)


def tree_snapshot(root: Path) -> TreeSnapshot:
    """Hash sorted relative paths and bytes for every file in a tree."""

    if not root.is_dir():
        raise PilotEvidenceError(f"Tree does not exist: {root}")
    digest = hashlib.sha256()
    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return TreeSnapshot(file_count=len(files), tree_digest=digest.hexdigest())


def output_path_identity(path: Path) -> str:
    """Return a local operational path identity without exposing the path."""

    normalized = path.resolve().as_posix().casefold()
    return sha256_bytes(normalized.encode("utf-8"))


def normalized_preparation_command(
    *,
    python_executable: Path,
    source: Path,
    metadata: Path,
    selection: Path,
    output: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    near_duplicate_threshold: int,
) -> list[str]:
    """Build the exact normalized argv contract owned by the foreground runner."""

    return [
        python_executable.resolve().as_posix(),
        "-m",
        "image_colorizer.cli",
        "prepare",
        "--source",
        source.resolve().as_posix(),
        "--metadata",
        metadata.resolve().as_posix(),
        "--selection",
        selection.resolve().as_posix(),
        "--output",
        output.resolve().as_posix(),
        "--seed",
        str(seed),
        "--train-ratio",
        format(train_ratio, ".17g"),
        "--val-ratio",
        format(validation_ratio, ".17g"),
        "--test-ratio",
        format(test_ratio, ".17g"),
        "--near-duplicate-threshold",
        str(near_duplicate_threshold),
    ]


def _evidence_hash(model: BaseModel) -> str:
    return sha256_bytes(
        canonical_json_bytes(model.model_dump(mode="json", exclude={"evidence_sha256"}))
    )


def finalize_preparation_evidence(
    evidence: Phase2CPreparationProcessEvidenceV1,
) -> Phase2CPreparationProcessEvidenceV1:
    """Set the canonical self-hash after every evidence field is final."""

    return evidence.model_copy(update={"evidence_sha256": _evidence_hash(evidence)})


def finalize_near_review_evidence(
    evidence: NearDuplicateReviewEvidenceV2,
) -> NearDuplicateReviewEvidenceV2:
    """Set the canonical self-hash after every review field is final."""

    return evidence.model_copy(update={"evidence_sha256": _evidence_hash(evidence)})


def write_evidence(path: Path, evidence: BaseModel) -> None:
    """Write canonical evidence without replacing an existing local record."""

    if path.exists():
        raise PilotEvidenceError(f"Refusing to replace existing evidence: {path}")
    write_canonical_json(path, evidence)


def _load_evidence[ModelType: BaseModel](
    path: Path,
    model_type: type[ModelType],
) -> ModelType:
    try:
        raw_bytes = path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
        model = model_type.model_validate(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise PilotEvidenceError(f"Invalid pilot evidence '{path}': {exc}") from exc
    if raw_bytes != canonical_json_bytes(model):
        raise PilotEvidenceError(f"Pilot evidence is not canonical JSON: {path}")
    if getattr(model, "evidence_sha256", None) != _evidence_hash(model):
        raise PilotEvidenceError(f"Pilot evidence self-hash mismatch: {path}")
    return model


def load_preparation_evidence(
    path: Path,
) -> Phase2CPreparationProcessEvidenceV1:
    """Load canonical self-hashed preparation-process evidence."""

    return _load_evidence(path, Phase2CPreparationProcessEvidenceV1)


def load_near_review_evidence(path: Path) -> NearDuplicateReviewEvidenceV2:
    """Load canonical self-hashed near-duplicate review evidence."""

    return _load_evidence(path, NearDuplicateReviewEvidenceV2)


def _prepared_entries(
    prepared: Path,
    root: RootManifest,
) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    for split in ("train", "validation", "test"):
        manifest = SplitManifest.model_validate_json(
            (prepared / root.split_manifests[split]).read_bytes()
        )
        if manifest.split != split:
            raise PilotEvidenceError(f"Prepared split manifest disagrees for {split!r}.")
        entries.extend(manifest.entries)
    return entries


def _canonical_pair_records(
    entries: list[ManifestEntry],
    threshold: int,
) -> list[dict[str, Any]]:
    result = exact_dhash_bktree_search(entries, threshold)
    records = [
        {
            "left_source_id": pair.left_source_id,
            "right_source_id": pair.right_source_id,
            "left_split": pair.left_split,
            "right_split": pair.right_split,
            "hamming_distance": pair.hamming_distance,
        }
        for pair in result.pairs
    ]
    return sorted(
        records,
        key=lambda item: (
            item["left_source_id"],
            item["right_source_id"],
        ),
    )


def pair_set_sha256(records: list[dict[str, Any]]) -> str:
    """Hash the exact sorted canonical near-pair records."""

    return sha256_bytes(canonical_json_bytes(records))


def _entries_are_grouped(left: ManifestEntry, right: ManifestEntry) -> bool:
    exact_identity = any(
        getattr(left, field) == getattr(right, field)
        for field in (
            "source_sha256",
            "prepared_rgb_sha256",
            "prepared_grayscale_sha256",
        )
    )
    return (left.group_id is not None and left.group_id == right.group_id) or exact_identity


def _validate_disposition_semantics(
    disposition: NearDuplicateDispositionRecord,
    *,
    left: ManifestEntry,
    right: ManifestEntry,
) -> None:
    grouped = _entries_are_grouped(left, right)
    same_split = left.split == right.split
    if disposition.disposition == "SAME_SPLIT":
        if not same_split:
            raise PilotEvidenceError(
                f"Cross-split pair cannot be SAME_SPLIT: {disposition.pair_key}."
            )
        if grouped:
            raise PilotEvidenceError(
                f"Grouped pair must retain GROUPED evidence: {disposition.pair_key}."
            )
    elif disposition.disposition == "GROUPED" and not grouped:
        raise PilotEvidenceError(
            f"Near-duplicate pair lacks a legitimate grouping identity: " f"{disposition.pair_key}."
        )
    elif (
        not same_split
        and not grouped
        and disposition.disposition not in {"ACCEPTED_BENIGN", "EXCLUDE_FROM_PILOT", "UNRESOLVED"}
    ):
        raise PilotEvidenceError(
            "Ungrouped cross-split pair lacks a manual review disposition: "
            f"{disposition.pair_key}."
        )


def near_review_exclusion_is_effective(
    disposition: NearDuplicateDispositionRecord,
    prepared_source_ids: set[str],
) -> bool:
    """Return whether an exclusion actually removed at least one pair member."""

    return disposition.disposition == "EXCLUDE_FROM_PILOT" and (
        disposition.left_source_id not in prepared_source_ids
        or disposition.right_source_id not in prepared_source_ids
    )


def build_near_review_evidence(
    *,
    prepared: Path,
    selection_manifest_sha256: str,
    decisions: dict[str, ManualNearDuplicateDisposition],
) -> NearDuplicateReviewEvidenceV2:
    """Build complete bound review evidence from current prepared manifests."""

    manifest_bytes = (prepared / "manifest.json").read_bytes()
    root = RootManifest.model_validate_json(manifest_bytes)
    entries = _prepared_entries(prepared, root)
    by_id = {entry.source_id: entry for entry in entries}
    records = _canonical_pair_records(entries, root.near_duplicates.threshold)
    known_keys = {f"{record['left_source_id']}|{record['right_source_id']}" for record in records}
    unknown = set(decisions) - known_keys
    if unknown:
        raise PilotEvidenceError(
            f"Near-duplicate decisions contain unknown pairs: {sorted(unknown)}"
        )
    invalid = {key: value for key, value in decisions.items() if value not in MANUAL_DISPOSITIONS}
    if invalid:
        raise PilotEvidenceError(
            "Near-duplicate manual decisions may only use ACCEPTED_BENIGN, "
            f"EXCLUDE_FROM_PILOT, or UNRESOLVED: {invalid}."
        )
    dispositions: list[NearDuplicateDispositionRecord] = []
    for record in records:
        left = by_id[record["left_source_id"]]
        right = by_id[record["right_source_id"]]
        key = f"{left.source_id}|{right.source_id}"
        grouped = _entries_are_grouped(left, right)
        if grouped:
            disposition: NearDuplicateDisposition = "GROUPED"
        elif key in decisions:
            disposition = decisions[key]
        elif left.split == right.split:
            disposition = "SAME_SPLIT"
        else:
            disposition = "UNRESOLVED"
        dispositions.append(
            NearDuplicateDispositionRecord(
                pair_key=key,
                left_source_id=left.source_id,
                right_source_id=right.source_id,
                left_split=left.split,
                right_split=right.split,
                hamming_distance=record["hamming_distance"],
                cross_split=left.split != right.split,
                disposition=disposition,
            )
        )
    counts = Counter(item.disposition for item in dispositions)
    distance_counts = Counter(str(item.hamming_distance) for item in dispositions)
    evidence = NearDuplicateReviewEvidenceV2(
        prepared_root_manifest_sha256=sha256_bytes(manifest_bytes),
        canonical_split_hash=root.canonical_split_hash,
        selection_manifest_sha256=selection_manifest_sha256,
        near_duplicate_algorithm=root.near_duplicates.algorithm,
        search_strategy=root.near_duplicates.strategy,
        threshold=root.near_duplicates.threshold,
        pair_set_sha256=pair_set_sha256(records),
        pair_keys=[item.pair_key for item in dispositions],
        dispositions=dispositions,
        counts_by_disposition={key: counts[key] for key in DISPOSITIONS},
        counts_by_hamming_distance=dict(
            sorted(distance_counts.items(), key=lambda item: int(item[0]))
        ),
        cross_split_count=sum(item.cross_split for item in dispositions),
        unresolved_count=counts["UNRESOLVED"],
        evidence_sha256="0" * 64,
    )
    return finalize_near_review_evidence(evidence)


def validate_preparation_evidence(
    evidence: Phase2CPreparationProcessEvidenceV1,
    *,
    source: Path,
    selection: Path,
    prepared: Path,
    expected_command: list[str],
) -> PreparationEvidenceVerification:
    """Cross-check process evidence against every current bound input and output."""

    current_source = tree_snapshot(source)
    selection_sha = sha256_file(selection)
    manifest_bytes = (prepared / "manifest.json").read_bytes()
    root = RootManifest.model_validate_json(manifest_bytes)
    current_prepared_count = tree_snapshot(prepared).file_count
    mismatches: list[str] = []
    if evidence.normalized_command != expected_command:
        mismatches.append("normalized command")
    if evidence.source_before != current_source or evidence.source_after != current_source:
        mismatches.append("source snapshot")
    if (
        evidence.selection_manifest_sha256_before != selection_sha
        or evidence.selection_manifest_sha256_after != selection_sha
    ):
        mismatches.append("selection SHA-256")
    if evidence.output_path_identity != output_path_identity(prepared):
        mismatches.append("output path identity")
    if not evidence.destination_initially_absent:
        mismatches.append("destination initially absent")
    if evidence.exit_code != 0:
        mismatches.append("preparation exit code")
    if not evidence.no_surviving_matching_child_process:
        mismatches.append("surviving child process")
    if evidence.prepared_root_manifest_sha256 != sha256_bytes(manifest_bytes):
        mismatches.append("prepared manifest SHA-256")
    if evidence.canonical_split_hash != root.canonical_split_hash:
        mismatches.append("canonical split hash")
    if evidence.prepared_file_count != current_prepared_count:
        mismatches.append("prepared file count")
    validation = evidence.source_bound_validation_result
    if evidence.source_bound_validation_exit_code != 0:
        mismatches.append("source-bound validation exit code")
    if validation.canonical_split_hash != root.canonical_split_hash:
        mismatches.append("source-bound validation split hash")
    if validation.source_count != root.source_count:
        mismatches.append("source-bound validation source count")
    if validation.actual_counts != root.actual_counts:
        mismatches.append("source-bound validation split counts")
    if not (
        validation.valid
        and validation.source_verified
        and validation.selection_bound
        and validation.selection_verified
    ):
        mismatches.append("source-bound validation assurance")
    if mismatches:
        raise PilotEvidenceError(
            "Preparation-process evidence disagrees with current artifacts: "
            f"{', '.join(mismatches)}."
        )
    return PreparationEvidenceVerification()


def validate_near_review_evidence(
    evidence: NearDuplicateReviewEvidenceV2,
    *,
    prepared: Path,
    selection_manifest_sha256: str,
) -> NearDuplicateReviewVerification:
    """Rebuild and compare the complete current prepared near-pair set."""

    manifest_bytes = (prepared / "manifest.json").read_bytes()
    root = RootManifest.model_validate_json(manifest_bytes)
    entries = _prepared_entries(prepared, root)
    records = _canonical_pair_records(entries, evidence.threshold)
    pair_keys = [f"{record['left_source_id']}|{record['right_source_id']}" for record in records]
    if evidence.prepared_root_manifest_sha256 != sha256_bytes(manifest_bytes):
        raise PilotEvidenceError("Near-review prepared manifest SHA-256 mismatch.")
    if evidence.canonical_split_hash != root.canonical_split_hash:
        raise PilotEvidenceError("Near-review canonical split hash mismatch.")
    if evidence.selection_manifest_sha256 != selection_manifest_sha256:
        raise PilotEvidenceError("Near-review selection manifest SHA-256 mismatch.")
    if evidence.near_duplicate_algorithm != root.near_duplicates.algorithm:
        raise PilotEvidenceError("Near-review algorithm mismatch.")
    if evidence.search_strategy != root.near_duplicates.strategy:
        raise PilotEvidenceError("Near-review search strategy mismatch.")
    if evidence.threshold != root.near_duplicates.threshold:
        raise PilotEvidenceError("Near-review threshold mismatch.")
    if evidence.pair_set_sha256 != pair_set_sha256(records):
        raise PilotEvidenceError("Near-review canonical pair-set hash mismatch.")
    if evidence.pair_keys != pair_keys:
        missing = sorted(set(pair_keys) - set(evidence.pair_keys))
        unknown = sorted(set(evidence.pair_keys) - set(pair_keys))
        raise PilotEvidenceError(
            f"Near-review pair set mismatch: missing={missing}, unknown={unknown}."
        )
    expected_by_key = {
        f"{record['left_source_id']}|{record['right_source_id']}": record for record in records
    }
    by_id = {entry.source_id: entry for entry in entries}
    for disposition in evidence.dispositions:
        expected = expected_by_key[disposition.pair_key]
        observed = {
            "left_source_id": disposition.left_source_id,
            "right_source_id": disposition.right_source_id,
            "left_split": disposition.left_split,
            "right_split": disposition.right_split,
            "hamming_distance": disposition.hamming_distance,
        }
        if observed != expected:
            raise PilotEvidenceError(f"Near-review pair record changed: {disposition.pair_key}.")
        _validate_disposition_semantics(
            disposition,
            left=by_id[disposition.left_source_id],
            right=by_id[disposition.right_source_id],
        )
    prepared_ids = {entry.source_id for entry in entries}
    ineffective_exclusions = sum(
        item.disposition == "EXCLUDE_FROM_PILOT"
        and not near_review_exclusion_is_effective(item, prepared_ids)
        for item in evidence.dispositions
    )
    return NearDuplicateReviewVerification(
        unresolved_count=evidence.unresolved_count,
        cross_split_count=evidence.cross_split_count,
        ineffective_exclusion_count=ineffective_exclusions,
    )


__all__ = [
    "MANUAL_DISPOSITIONS",
    "NEAR_REVIEW_POLICY_VERSION",
    "PREPARATION_EVIDENCE_ALGORITHM",
    "ManualNearDuplicateDisposition",
    "NearDuplicateDisposition",
    "NearDuplicateDispositionRecord",
    "NearDuplicateReviewEvidenceV2",
    "NearDuplicateReviewVerification",
    "Phase2CPreparationProcessEvidenceV1",
    "PilotEvidenceError",
    "PreparationEvidenceVerification",
    "TreeSnapshot",
    "build_near_review_evidence",
    "finalize_near_review_evidence",
    "finalize_preparation_evidence",
    "load_near_review_evidence",
    "load_preparation_evidence",
    "near_review_exclusion_is_effective",
    "normalized_preparation_command",
    "output_path_identity",
    "pair_set_sha256",
    "tree_snapshot",
    "validate_near_review_evidence",
    "validate_preparation_evidence",
    "write_evidence",
]
