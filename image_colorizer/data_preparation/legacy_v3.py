"""Frozen read-only validation for accepted prepared schema 3 / split-v2 evidence.

The models and algorithms in this module preserve the Phase 2A contract accepted
at commit unconfigured. Current schema-4 preparation
must not import or mutate this compatibility path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from dataset import SUPPORTED_IMAGE_SUFFIXES

from .algorithms import (
    duplicate_evidence,
    image_dhash,
    near_duplicate_comparison_count,
    near_duplicate_records,
    split_counts,
)
from .canonical import canonical_json_bytes, canonical_split_hash, sha256_bytes, sha256_file
from .preparation import (
    DataPreparationError,
    DiscoveredSource,
    SplitUnit,
    build_split_units,
    source_byte_snapshot,
    stable_source_id,
    validate_unique_normalized_paths,
)
from .schemas import (
    DuplicateEvidence,
    ManifestEntry,
    NearDuplicateRecord,
    PreparationConfiguration,
    SourceMetadata,
    SplitCounts,
    SplitName,
    SplitRatios,
    normalize_relative_posix_path,
)

LEGACY_MANIFEST_SCHEMA_VERSION = 3
LEGACY_PREPARATION_ALGORITHM_VERSION = "deterministic-png-split-v2"
LEGACY_NEAR_DUPLICATE_STRATEGY = "bounded-exhaustive-pairs-v1"
LEGACY_MAX_NEAR_DUPLICATE_COMPARISONS = 100_128
LEGACY_STAGING_MARKER = ".image-colorizer-staging-owner.json"
LEGACY_SPLIT_ORDER: tuple[SplitName, ...] = ("train", "validation", "test")
LEGACY_FIXED_SPLIT_MANIFESTS: dict[SplitName, str] = {
    "train": "manifests/train.json",
    "validation": "manifests/validation.json",
    "test": "manifests/test.json",
}


class LegacyDataValidationError(RuntimeError):
    """Raised when frozen prepared schema-3 verification fails."""


class LegacyNearDuplicateSummaryV1(BaseModel):
    """Frozen exhaustive dHash evidence used by prepared schema 3."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    algorithm: Literal["pillow-dhash-9x8-l-v1"] = "pillow-dhash-9x8-l-v1"
    strategy: Literal["bounded-exhaustive-pairs-v1"] = "bounded-exhaustive-pairs-v1"
    threshold: int = Field(ge=0, le=16)
    source_count: int = Field(ge=1)
    comparison_count: int = Field(ge=0)
    comparison_limit: Literal[100128] = 100_128
    pairs: list[NearDuplicateRecord]


class LegacySplitManifestV3(BaseModel):
    """Frozen canonical evidence for one schema-3 prepared split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[3] = 3
    split: SplitName
    entries: list[ManifestEntry]


class LegacyRootManifestV3(BaseModel):
    """Frozen root model for deterministic-png-split-v2 evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[3] = 3
    source_metadata: SourceMetadata
    preparation_algorithm_version: Literal["deterministic-png-split-v2"] = (
        "deterministic-png-split-v2"
    )
    preparation_configuration: PreparationConfiguration
    seed: int = Field(ge=0)
    requested_ratios: SplitRatios
    actual_counts: SplitCounts
    source_count: int = Field(ge=1)
    group_count: int = Field(ge=0)
    duplicate_evidence: DuplicateEvidence
    near_duplicates: LegacyNearDuplicateSummaryV1
    tool_version: Literal["0.1.0a0"] = "0.1.0a0"
    code_sha: str | None
    split_manifests: dict[SplitName, str]
    canonical_split_hash: str

    @field_validator("code_sha")
    @classmethod
    def validate_code_sha(cls, value: str | None) -> str | None:
        if value is not None and (
            len(value) != 40 or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("code_sha must be null or a lowercase 40-character Git SHA.")
        return value

    @field_validator("canonical_split_hash")
    @classmethod
    def validate_split_hash(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("canonical_split_hash must be a lowercase SHA-256.")
        return value

    @field_validator("split_manifests")
    @classmethod
    def validate_split_manifest_paths(
        cls,
        value: dict[SplitName, str],
    ) -> dict[SplitName, str]:
        if set(value) != {"train", "validation", "test"}:
            raise ValueError("split_manifests must contain train, validation, and test.")
        normalized: dict[SplitName, str] = {}
        for split, path in value.items():
            candidate = normalize_relative_posix_path(path)
            if candidate != path:
                raise ValueError(f"Split manifest path is not canonical: {path!r}.")
            normalized[split] = candidate
        return normalized


class LegacyValidationSummaryV1(BaseModel):
    """Machine-readable assurance for frozen schema-3 prepared data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: Literal[True] = True
    schema_version: Literal[3] = 3
    preparation_algorithm_version: Literal["deterministic-png-split-v2"] = (
        "deterministic-png-split-v2"
    )
    canonical_split_hash: str
    source_count: int = Field(ge=1)
    actual_counts: SplitCounts
    files_verified: int = Field(ge=1)
    source_verified: bool
    source_files_verified: int = Field(ge=0)
    selection_bound: Literal[False] = False
    selection_verified: Literal[False] = False
    assignment_verified: bool


def _load_canonical_model[ModelType: BaseModel](
    path: Path,
    model_type: type[ModelType],
) -> ModelType:
    try:
        raw_bytes = path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LegacyDataValidationError(f"Invalid legacy manifest '{path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise LegacyDataValidationError(
            f"Invalid legacy manifest '{path}': expected a JSON object."
        )
    if raw.get("schema_version") != LEGACY_MANIFEST_SCHEMA_VERSION:
        raise LegacyDataValidationError(
            "Unsupported legacy manifest schema version "
            f"{raw.get('schema_version')!r} in '{path}'; expected 3."
        )
    if model_type is LegacyRootManifestV3 and (
        raw.get("preparation_algorithm_version") != LEGACY_PREPARATION_ALGORITHM_VERSION
    ):
        raise LegacyDataValidationError(
            "Unsupported legacy preparation algorithm version "
            f"{raw.get('preparation_algorithm_version')!r}; expected "
            f"{LEGACY_PREPARATION_ALGORITHM_VERSION!r}."
        )
    try:
        model = model_type.model_validate(raw)
    except ValidationError as exc:
        raise LegacyDataValidationError(f"Invalid legacy manifest '{path}': {exc}") from exc
    if raw_bytes != canonical_json_bytes(model):
        raise LegacyDataValidationError(f"Legacy manifest is not canonical JSON: {path}")
    return model


def load_legacy_root_manifest(prepared_root: Path) -> LegacyRootManifestV3:
    """Load the canonical frozen root manifest."""

    return _load_canonical_model(
        prepared_root / "manifest.json",
        LegacyRootManifestV3,
    )


def read_legacy_split_manifest(
    prepared_root: Path,
    split: SplitName,
) -> LegacySplitManifestV3:
    """Load one canonical frozen split manifest."""

    manifest = _load_canonical_model(
        prepared_root / LEGACY_FIXED_SPLIT_MANIFESTS[split],
        LegacySplitManifestV3,
    )
    if manifest.split != split:
        raise LegacyDataValidationError(
            f"Legacy split manifest is for {manifest.split!r}, expected {split!r}."
        )
    return manifest


def _safe_prepared_path(prepared_root: Path, relative: str) -> Path:
    candidate = prepared_root / Path(relative)
    try:
        candidate.resolve().relative_to(prepared_root.resolve())
    except (OSError, ValueError) as exc:
        raise LegacyDataValidationError(
            f"Legacy manifest path escapes the prepared root: {relative!r}"
        ) from exc
    return candidate


def _assert_unique(values: Iterable[str], label: str) -> None:
    observed: set[str] = set()
    for value in values:
        if value in observed:
            raise LegacyDataValidationError(f"Duplicate {label}: {value}")
        observed.add(value)


def _assign_split_units_v2(
    units: list[SplitUnit],
    *,
    seed: int,
    ratios: SplitRatios,
) -> dict[int, SplitName]:
    if seed < 0:
        raise DataPreparationError("Seed must be non-negative.")
    if not units:
        raise DataPreparationError("At least one independent split unit is required.")
    ordered = sorted(
        units,
        key=lambda unit: (
            hashlib.sha256(
                (f"{LEGACY_PREPARATION_ALGORITHM_VERSION}\0" f"{seed}\0{unit.identity}").encode()
            ).hexdigest(),
            unit.identity,
        ),
    )
    total_images = sum(unit.image_count for unit in ordered)
    ratio_values: dict[SplitName, float] = {
        "train": ratios.train,
        "validation": ratios.validation,
        "test": ratios.test,
    }
    targets = {split: ratio_values[split] * total_images for split in LEGACY_SPLIT_ORDER}
    counts: dict[SplitName, int] = dict.fromkeys(LEGACY_SPLIT_ORDER, 0)
    required = [split for split in LEGACY_SPLIT_ORDER if ratio_values[split] > 0.0]
    assignments: dict[int, SplitName] = {}
    for unit_index, unit in enumerate(ordered):
        remaining_units = len(ordered) - unit_index
        empty_required = [split for split in required if counts[split] == 0]
        if remaining_units == len(empty_required) and empty_required:
            selected = empty_required[0]
        else:
            selected = max(
                LEGACY_SPLIT_ORDER,
                key=lambda split: (
                    targets[split] - counts[split],
                    -LEGACY_SPLIT_ORDER.index(split),
                ),
            )
        for member_index in unit.member_indexes:
            assignments[member_index] = selected
        counts[selected] += unit.image_count
    return assignments


def _discover_sources_v2(
    source_root: Path,
    metadata: SourceMetadata,
) -> list[DiscoveredSource]:
    if not source_root.is_dir():
        raise DataPreparationError(f"Source directory does not exist: {source_root}")
    candidates: list[tuple[str, Path]] = []
    for candidate in source_root.rglob("*"):
        if not candidate.is_file():
            continue
        relative = normalize_relative_posix_path(candidate.relative_to(source_root).as_posix())
        if candidate.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise DataPreparationError(
                f"Unsupported source file '{relative}'. "
                f"Supported suffixes: {sorted(SUPPORTED_IMAGE_SUFFIXES)}"
            )
        candidates.append((relative, candidate))
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        raise DataPreparationError(f"No supported source images found in: {source_root}")
    validate_unique_normalized_paths([relative for relative, _ in candidates])
    candidate_paths = {relative for relative, _ in candidates}
    unknown_mappings = set(metadata.source_to_group_mapping) - candidate_paths
    if unknown_mappings:
        raise DataPreparationError(
            "Group mapping refers to undiscovered source path(s): "
            f"{', '.join(sorted(unknown_mappings))}"
        )

    sources: list[DiscoveredSource] = []
    source_ids: set[str] = set()
    for relative, candidate in candidates:
        try:
            source_bytes = candidate.read_bytes()
        except OSError as exc:
            raise DataPreparationError(f"Unable to read source file '{relative}': {exc}") from exc
        snapshot = source_byte_snapshot(source_bytes, relative)
        source_id = stable_source_id(relative)
        if source_id in source_ids:
            raise DataPreparationError(f"Stable source ID collision detected: {source_id}")
        source_ids.add(source_id)
        sources.append(
            DiscoveredSource(
                path=candidate,
                relative_path=relative,
                source_id=source_id,
                group_id=metadata.source_to_group_mapping.get(relative),
                source_sha256=snapshot.source_sha256,
                prepared_rgb_sha256=sha256_bytes(snapshot.rgb_bytes),
                prepared_grayscale_sha256=sha256_bytes(snapshot.grayscale_bytes),
                width=snapshot.width,
                height=snapshot.height,
                image_fingerprint=snapshot.image_fingerprint,
            )
        )
    return sources


def _validate_no_cross_split(
    entries: list[ManifestEntry],
    *,
    attribute: str,
    label: str,
    skip_null: bool = False,
) -> None:
    assignments: dict[str, SplitName] = {}
    for entry in entries:
        raw_value = getattr(entry, attribute)
        if raw_value is None and skip_null:
            continue
        value = str(raw_value)
        previous = assignments.setdefault(value, entry.split)
        if previous != entry.split:
            raise LegacyDataValidationError(
                f"{label} {value!r} crosses splits: {previous} and {entry.split}."
            )


def _validate_identities_and_groups(
    root: LegacyRootManifestV3,
    entries: list[ManifestEntry],
) -> None:
    entry_paths = {entry.source_relative_path for entry in entries}
    unknown_mapping_paths = set(root.source_metadata.source_to_group_mapping) - entry_paths
    if unknown_mapping_paths:
        raise LegacyDataValidationError(
            "Legacy source-to-group mapping contains paths absent from entries: "
            f"{sorted(unknown_mapping_paths)}"
        )
    for entry in entries:
        if entry.source_id != stable_source_id(entry.source_relative_path):
            raise LegacyDataValidationError(
                f"Legacy source_id is not canonical for {entry.source_relative_path!r}."
            )
        if entry.group_id != root.source_metadata.source_to_group_mapping.get(
            entry.source_relative_path
        ):
            raise LegacyDataValidationError(
                f"Legacy group_id disagrees for {entry.source_relative_path!r}."
            )


def _validate_assignment_reconstruction(
    root: LegacyRootManifestV3,
    entries: list[ManifestEntry],
) -> None:
    try:
        units = build_split_units(entries)
        assignments = _assign_split_units_v2(
            units,
            seed=root.seed,
            ratios=root.requested_ratios,
        )
    except (DataPreparationError, ValueError) as exc:
        raise LegacyDataValidationError(
            f"Unable to reconstruct deterministic split-v2 assignment: {exc}"
        ) from exc
    mismatches = [
        (entry.source_id, entry.split, assignments[index])
        for index, entry in enumerate(entries)
        if entry.split != assignments[index]
    ]
    if mismatches:
        raise LegacyDataValidationError(
            "Recorded split assignment does not match deterministic split-v2: " f"{mismatches}"
        )
    ratio_values = {
        "train": root.requested_ratios.train,
        "validation": root.requested_ratios.validation,
        "test": root.requested_ratios.test,
    }
    required = [split for split, ratio in ratio_values.items() if ratio > 0.0]
    if len(units) >= len(required):
        missing = [
            split for split in required if not any(entry.split == split for entry in entries)
        ]
        if missing:
            raise LegacyDataValidationError(
                f"Positive-ratio legacy split non-emptiness failed: {missing}"
            )


def _validate_source_bound(
    source_root: Path,
    root: LegacyRootManifestV3,
    entries: list[ManifestEntry],
) -> int:
    try:
        discovered = _discover_sources_v2(source_root, root.source_metadata)
    except DataPreparationError as exc:
        raise LegacyDataValidationError(f"Legacy source-bound discovery failed: {exc}") from exc
    discovered_by_path = {item.relative_path: item for item in discovered}
    entries_by_path = {item.source_relative_path: item for item in entries}
    if set(discovered_by_path) != set(entries_by_path):
        raise LegacyDataValidationError(
            "Legacy source-bound path set mismatch: "
            f"added={sorted(set(discovered_by_path) - set(entries_by_path))}, "
            f"missing_or_renamed={sorted(set(entries_by_path) - set(discovered_by_path))}."
        )
    fields = (
        "source_id",
        "group_id",
        "source_sha256",
        "prepared_rgb_sha256",
        "prepared_grayscale_sha256",
        "width",
        "height",
        "image_fingerprint",
    )
    for relative_path in sorted(entries_by_path):
        source = discovered_by_path[relative_path]
        entry = entries_by_path[relative_path]
        for field in fields:
            if getattr(source, field) != getattr(entry, field):
                raise LegacyDataValidationError(
                    f"Legacy source-bound {field} mismatch for {relative_path!r}."
                )
    return len(discovered)


def _validate_entry_files(prepared_root: Path, entry: ManifestEntry) -> int:
    expected_rgb = f"{entry.split}/{entry.source_id}_after.png"
    expected_grayscale = f"{entry.split}/{entry.source_id}_before.png"
    if entry.rgb_output_path != expected_rgb:
        raise LegacyDataValidationError(
            f"Legacy RGB output path is not deterministic for {entry.source_id}."
        )
    if entry.grayscale_output_path != expected_grayscale:
        raise LegacyDataValidationError(
            f"Legacy grayscale output path is not deterministic for {entry.source_id}."
        )
    rgb_path = _safe_prepared_path(prepared_root, entry.rgb_output_path)
    grayscale_path = _safe_prepared_path(prepared_root, entry.grayscale_output_path)
    for path in (rgb_path, grayscale_path):
        if not path.is_file() or path.is_symlink():
            raise LegacyDataValidationError(f"Legacy prepared file is invalid: {path}")
    if sha256_file(rgb_path) != entry.prepared_rgb_sha256:
        raise LegacyDataValidationError(
            f"Legacy prepared RGB hash mismatch: {entry.rgb_output_path}"
        )
    if sha256_file(grayscale_path) != entry.prepared_grayscale_sha256:
        raise LegacyDataValidationError(
            f"Legacy prepared grayscale hash mismatch: {entry.grayscale_output_path}"
        )
    try:
        with Image.open(rgb_path) as opened:
            opened.load()
            if opened.mode != "RGB" or opened.size != (entry.width, entry.height):
                raise LegacyDataValidationError(
                    f"Legacy prepared RGB shape disagrees: {entry.rgb_output_path}"
                )
            rgb = opened.copy()
        with Image.open(grayscale_path) as opened:
            opened.load()
            if opened.mode != "L" or opened.size != (entry.width, entry.height):
                raise LegacyDataValidationError(
                    "Legacy prepared grayscale shape disagrees: " f"{entry.grayscale_output_path}"
                )
            grayscale = opened.copy()
    except (OSError, UnidentifiedImageError) as exc:
        raise LegacyDataValidationError(
            f"Unable to decode legacy prepared pair for {entry.source_id}: {exc}"
        ) from exc
    if grayscale.tobytes() != rgb.convert("L").tobytes():
        raise LegacyDataValidationError(
            f"Legacy grayscale pixels were not derived from RGB: {entry.source_id}"
        )
    if image_dhash(rgb) != entry.image_fingerprint:
        raise LegacyDataValidationError(f"Legacy image fingerprint mismatch: {entry.source_id}")
    return 2


def validate_legacy_prepared_dataset(
    prepared_root: Path,
    *,
    source_root: Path | None = None,
    allow_staging_marker: bool = False,
) -> LegacyValidationSummaryV1:
    """Independently validate accepted prepared schema 3 / split-v2 evidence."""

    if not prepared_root.is_dir():
        raise LegacyDataValidationError(
            f"Legacy prepared dataset directory does not exist: {prepared_root}"
        )
    root = load_legacy_root_manifest(prepared_root)
    if root.split_manifests != LEGACY_FIXED_SPLIT_MANIFESTS:
        raise LegacyDataValidationError(
            "Legacy split manifest locations do not match the frozen contract."
        )
    entries: list[ManifestEntry] = []
    expected_files = {"manifest.json"}
    for split in LEGACY_SPLIT_ORDER:
        manifest = read_legacy_split_manifest(prepared_root, split)
        if manifest.entries != sorted(
            manifest.entries,
            key=lambda item: item.source_id,
        ):
            raise LegacyDataValidationError(
                f"Legacy {split} entries are not in canonical source-ID order."
            )
        if any(entry.split != split for entry in manifest.entries):
            raise LegacyDataValidationError(
                f"Legacy {split} manifest contains an entry assigned elsewhere."
            )
        entries.extend(manifest.entries)
        expected_files.add(root.split_manifests[split])
    if len(entries) != root.source_count:
        raise LegacyDataValidationError("Legacy root source_count disagrees with split manifests.")
    _assert_unique((entry.source_id for entry in entries), "legacy source_id")
    _assert_unique(
        (entry.source_relative_path for entry in entries),
        "legacy source path",
    )
    _assert_unique((entry.rgb_output_path for entry in entries), "legacy RGB path")
    _assert_unique(
        (entry.grayscale_output_path for entry in entries),
        "legacy grayscale path",
    )
    _validate_identities_and_groups(root, entries)
    for attribute, label, skip_null in (
        ("source_id", "legacy source_id", False),
        ("group_id", "legacy group_id", True),
        ("source_sha256", "legacy source SHA-256", False),
        ("prepared_rgb_sha256", "legacy prepared RGB SHA-256", False),
        (
            "prepared_grayscale_sha256",
            "legacy prepared grayscale SHA-256",
            False,
        ),
    ):
        _validate_no_cross_split(
            entries,
            attribute=attribute,
            label=label,
            skip_null=skip_null,
        )
    _validate_assignment_reconstruction(root, entries)

    files_verified = 0
    for entry in entries:
        files_verified += _validate_entry_files(prepared_root, entry)
        expected_files.update({entry.rgb_output_path, entry.grayscale_output_path})
    source_files_verified = (
        _validate_source_bound(source_root, root, entries) if source_root is not None else 0
    )
    counts = split_counts(entries)
    recomputed_counts = SplitCounts(
        train=counts["train"],
        validation=counts["validation"],
        test=counts["test"],
    )
    if root.actual_counts != recomputed_counts:
        raise LegacyDataValidationError(
            f"Legacy actual_counts disagree with split manifests: {counts}"
        )
    group_count = len({entry.group_id for entry in entries if entry.group_id is not None})
    if root.group_count != group_count:
        raise LegacyDataValidationError("Legacy group_count disagrees.")
    try:
        duplicates = duplicate_evidence(entries)
    except ValueError as exc:
        raise LegacyDataValidationError(str(exc)) from exc
    if root.duplicate_evidence != duplicates:
        raise LegacyDataValidationError("Legacy duplicate evidence disagrees with split manifests.")
    comparison_count = near_duplicate_comparison_count(len(entries))
    if comparison_count > LEGACY_MAX_NEAR_DUPLICATE_COMPARISONS:
        raise LegacyDataValidationError("Legacy near-duplicate comparison workload exceeds 100128.")
    near = near_duplicate_records(
        entries,
        root.preparation_configuration.near_duplicate_threshold,
    )
    if (
        root.near_duplicates.source_count != len(entries)
        or root.near_duplicates.comparison_count != comparison_count
    ):
        raise LegacyDataValidationError("Legacy near-duplicate workload evidence disagrees.")
    if root.near_duplicates.pairs != near:
        raise LegacyDataValidationError(
            "Legacy near-duplicate summary disagrees with prepared images."
        )
    if root.near_duplicates.threshold != root.preparation_configuration.near_duplicate_threshold:
        raise LegacyDataValidationError("Legacy near-duplicate thresholds disagree.")
    split_hash = canonical_split_hash(root, entries)
    if root.canonical_split_hash != split_hash:
        raise LegacyDataValidationError(
            "Legacy canonical split hash mismatch: "
            f"recorded={root.canonical_split_hash}, recomputed={split_hash}."
        )
    actual_files: set[str] = set()
    for path in prepared_root.rglob("*"):
        if path.is_symlink():
            raise LegacyDataValidationError(f"Legacy prepared dataset contains a symlink: {path}")
        if path.is_file():
            actual_files.add(path.relative_to(prepared_root).as_posix())
    if allow_staging_marker:
        expected_files.add(LEGACY_STAGING_MARKER)
    missing = expected_files - actual_files
    unexpected = actual_files - expected_files
    if missing:
        raise LegacyDataValidationError(
            f"Legacy prepared dataset is missing files: {sorted(missing)}"
        )
    if unexpected:
        raise LegacyDataValidationError(
            f"Legacy prepared dataset contains unexpected files: {sorted(unexpected)}"
        )
    return LegacyValidationSummaryV1(
        canonical_split_hash=root.canonical_split_hash,
        source_count=root.source_count,
        actual_counts=root.actual_counts,
        files_verified=files_verified + 4,
        source_verified=source_root is not None,
        source_files_verified=source_files_verified,
        assignment_verified=True,
    )


def legacy_entries(
    prepared_root: Path,
    splits: Sequence[SplitName] = LEGACY_SPLIT_ORDER,
) -> list[ManifestEntry]:
    """Return canonical entries through the frozen split-manifest reader."""

    return [
        entry
        for split in splits
        for entry in read_legacy_split_manifest(prepared_root, split).entries
    ]


__all__ = [
    "LEGACY_MANIFEST_SCHEMA_VERSION",
    "LEGACY_PREPARATION_ALGORITHM_VERSION",
    "LegacyDataValidationError",
    "LegacyRootManifestV3",
    "LegacySplitManifestV3",
    "LegacyValidationSummaryV1",
    "legacy_entries",
    "load_legacy_root_manifest",
    "read_legacy_split_manifest",
    "validate_legacy_prepared_dataset",
]
