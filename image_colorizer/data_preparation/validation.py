"""Independent recomputation and validation of prepared-dataset evidence."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ValidationError

from .algorithms import (
    duplicate_evidence,
    image_dhash,
    split_counts,
)
from .canonical import canonical_json_bytes, canonical_split_hash, sha256_file
from .near_duplicate_index import exact_dhash_bktree_search
from .preparation import (
    DataPreparationError,
    assign_split_units,
    build_split_units,
    discover_sources,
    stable_source_id,
)
from .schemas import (
    MANIFEST_SCHEMA_VERSION,
    PREPARATION_ALGORITHM_VERSION,
    ManifestEntry,
    RootManifest,
    SplitCounts,
    SplitManifest,
    SplitName,
    ValidationSummary,
)
from .selection_schemas import SourceSelectionManifest
from .source_selection import SourceSelectionError, validate_source_selection

STAGING_MARKER = ".image-colorizer-staging-owner.json"
FIXED_SPLIT_MANIFESTS: dict[SplitName, str] = {
    "train": "manifests/train.json",
    "validation": "manifests/validation.json",
    "test": "manifests/test.json",
}


class DataValidationError(RuntimeError):
    """Raised when independent prepared-data verification fails."""


def _load_canonical_model[ModelType: BaseModel](
    path: Path,
    model_type: type[ModelType],
) -> ModelType:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DataValidationError(f"Unable to read manifest '{path}': {exc}") from exc
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Invalid manifest '{path}': {exc}") from exc
    if model_type in (RootManifest, SplitManifest):
        if not isinstance(raw, dict):
            raise DataValidationError(f"Invalid manifest '{path}': expected a JSON object.")
        recorded_schema = raw.get("schema_version")
        if recorded_schema != MANIFEST_SCHEMA_VERSION:
            raise DataValidationError(
                "Unsupported manifest schema version "
                f"{recorded_schema!r} in '{path}'; expected {MANIFEST_SCHEMA_VERSION}."
            )
    if model_type is RootManifest:
        recorded_algorithm = raw.get("preparation_algorithm_version")
        if recorded_algorithm != PREPARATION_ALGORITHM_VERSION:
            raise DataValidationError(
                "Unsupported preparation algorithm version "
                f"{recorded_algorithm!r} in '{path}'; "
                f"expected {PREPARATION_ALGORITHM_VERSION!r}."
            )
    try:
        model = model_type.model_validate(raw)
    except ValidationError as exc:
        raise DataValidationError(f"Invalid manifest '{path}': {exc}") from exc
    if raw_bytes != canonical_json_bytes(model):
        raise DataValidationError(f"Manifest is not canonical JSON: {path}")
    return model


def _safe_prepared_path(prepared_root: Path, relative: str) -> Path:
    candidate = prepared_root / Path(relative)
    try:
        candidate.resolve().relative_to(prepared_root.resolve())
    except (OSError, ValueError) as exc:
        raise DataValidationError(f"Manifest path escapes the prepared root: {relative!r}") from exc
    return candidate


def _assert_unique(values: Iterable[str], label: str) -> None:
    observed: set[str] = set()
    for value in values:
        if value in observed:
            raise DataValidationError(f"Duplicate {label}: {value}")
        observed.add(value)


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
            raise DataValidationError(
                f"{label} {value!r} crosses splits: {previous} and {entry.split}."
            )


def _validate_canonical_identities_and_groups(
    root: RootManifest,
    entries: list[ManifestEntry],
) -> None:
    entry_paths = {entry.source_relative_path for entry in entries}
    mapping_paths = set(root.source_metadata.source_to_group_mapping)
    unknown_mapping_paths = mapping_paths - entry_paths
    if unknown_mapping_paths:
        raise DataValidationError(
            "Root source-to-group mapping contains path(s) absent from entries: "
            f"{sorted(unknown_mapping_paths)}"
        )

    for entry in entries:
        expected_source_id = stable_source_id(entry.source_relative_path)
        if entry.source_id != expected_source_id:
            raise DataValidationError(
                f"source_id is not canonical for {entry.source_relative_path!r}: "
                f"recorded={entry.source_id!r}, expected={expected_source_id!r}."
            )
        expected_group = root.source_metadata.source_to_group_mapping.get(
            entry.source_relative_path
        )
        if entry.group_id != expected_group:
            raise DataValidationError(
                f"group_id disagrees with source metadata for "
                f"{entry.source_relative_path!r}: recorded={entry.group_id!r}, "
                f"expected={expected_group!r}."
            )


def _validate_assignment_reconstruction(
    root: RootManifest,
    entries: list[ManifestEntry],
) -> None:
    try:
        units = build_split_units(entries)
        expected_assignments = assign_split_units(
            units,
            seed=root.seed,
            ratios=root.requested_ratios,
        )
    except (DataPreparationError, ValueError) as exc:
        raise DataValidationError(
            f"Unable to reconstruct deterministic split assignment: {exc}"
        ) from exc

    mismatches = [
        (
            entry.source_id,
            entry.split,
            expected_assignments[index],
        )
        for index, entry in enumerate(entries)
        if entry.split != expected_assignments[index]
    ]
    if mismatches:
        raise DataValidationError(
            "Recorded split assignment does not match the deterministic algorithm: " f"{mismatches}"
        )

    ratio_values: dict[SplitName, float] = {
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
            raise DataValidationError(
                "Positive-ratio split non-emptiness invariant failed for "
                f"independent units: {missing}"
            )


def _validate_source_bound_evidence(
    source_root: Path,
    root: RootManifest,
    entries: list[ManifestEntry],
    selection_manifest: SourceSelectionManifest | None,
    selection_manifest_sha256: str | None,
) -> int:
    selected_paths: set[str] | None = None
    if root.source_selection is not None:
        if selection_manifest is None or selection_manifest_sha256 is None:
            raise DataValidationError(
                "Prepared data is selection-bound; --selection evidence is required."
            )
        if root.source_selection.selection_manifest_sha256 != selection_manifest_sha256:
            raise DataValidationError("Selection manifest SHA-256 disagrees with prepared data.")
        try:
            validate_source_selection(source_root, selection_manifest)
        except SourceSelectionError as exc:
            raise DataValidationError(f"Source selection validation failed: {exc}") from exc
        binding = root.source_selection
        if (
            binding.original_source_root_identity
            != selection_manifest.original_source_root_identity
            or binding.selected_set_hash != selection_manifest.selected_set_hash
            or binding.selected_file_count != selection_manifest.selected_file_count
            or binding.excluded_file_count != selection_manifest.excluded_file_count
            or binding.pair_audit_summary != selection_manifest.pair_audit_summary
        ):
            raise DataValidationError("Selection binding disagrees with the selection manifest.")
        selected_paths = set(selection_manifest.selected_normalized_paths)
    elif selection_manifest is not None or selection_manifest_sha256 is not None:
        raise DataValidationError("Selection evidence was supplied for unbound prepared data.")
    try:
        discovered = discover_sources(
            source_root, root.source_metadata, selected_paths=selected_paths
        )
    except DataPreparationError as exc:
        raise DataValidationError(f"Source-bound discovery failed: {exc}") from exc

    discovered_by_path = {source.relative_path: source for source in discovered}
    entries_by_path = {entry.source_relative_path: entry for entry in entries}
    if set(discovered_by_path) != set(entries_by_path):
        raise DataValidationError(
            "Source-bound path set mismatch: "
            f"added={sorted(set(discovered_by_path) - set(entries_by_path))}, "
            f"missing_or_renamed={sorted(set(entries_by_path) - set(discovered_by_path))}."
        )

    evidence_fields = (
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
        for field in evidence_fields:
            if getattr(source, field) != getattr(entry, field):
                raise DataValidationError(f"Source-bound {field} mismatch for {relative_path!r}.")
    return len(discovered)


def _validate_entry_files(prepared_root: Path, entry: ManifestEntry) -> int:
    expected_rgb = f"{entry.split}/{entry.source_id}_after.png"
    expected_grayscale = f"{entry.split}/{entry.source_id}_before.png"
    if entry.rgb_output_path != expected_rgb:
        raise DataValidationError(
            f"RGB output path is not deterministic for {entry.source_id}: "
            f"{entry.rgb_output_path}"
        )
    if entry.grayscale_output_path != expected_grayscale:
        raise DataValidationError(
            f"Grayscale output path is not deterministic for {entry.source_id}: "
            f"{entry.grayscale_output_path}"
        )

    rgb_path = _safe_prepared_path(prepared_root, entry.rgb_output_path)
    grayscale_path = _safe_prepared_path(prepared_root, entry.grayscale_output_path)
    for path in (rgb_path, grayscale_path):
        if not path.is_file():
            raise DataValidationError(f"Prepared file is missing: {path}")
        if path.is_symlink():
            raise DataValidationError(f"Prepared files may not be symlinks: {path}")

    if sha256_file(rgb_path) != entry.prepared_rgb_sha256:
        raise DataValidationError(f"Prepared RGB hash mismatch: {entry.rgb_output_path}")
    if sha256_file(grayscale_path) != entry.prepared_grayscale_sha256:
        raise DataValidationError(
            f"Prepared grayscale hash mismatch: {entry.grayscale_output_path}"
        )

    try:
        with Image.open(rgb_path) as opened_rgb:
            opened_rgb.load()
            if opened_rgb.mode != "RGB":
                raise DataValidationError(
                    f"Prepared RGB image has mode {opened_rgb.mode}, expected RGB: "
                    f"{entry.rgb_output_path}"
                )
            if opened_rgb.size != (entry.width, entry.height):
                raise DataValidationError(
                    f"Prepared RGB dimensions disagree with manifest: {entry.rgb_output_path}"
                )
            rgb = opened_rgb.copy()
        with Image.open(grayscale_path) as opened_grayscale:
            opened_grayscale.load()
            if opened_grayscale.mode != "L":
                raise DataValidationError(
                    f"Prepared grayscale image has mode {opened_grayscale.mode}, expected L: "
                    f"{entry.grayscale_output_path}"
                )
            if opened_grayscale.size != (entry.width, entry.height):
                raise DataValidationError(
                    "Prepared grayscale dimensions disagree with manifest: "
                    f"{entry.grayscale_output_path}"
                )
            grayscale = opened_grayscale.copy()
    except (OSError, UnidentifiedImageError) as exc:
        raise DataValidationError(
            f"Unable to decode prepared pair for {entry.source_id}: {exc}"
        ) from exc

    if grayscale.tobytes() != rgb.convert("L").tobytes():
        raise DataValidationError(
            f"Grayscale pixels were not derived from prepared RGB: {entry.source_id}"
        )
    if image_dhash(rgb) != entry.image_fingerprint:
        raise DataValidationError(f"Image fingerprint mismatch: {entry.source_id}")
    return 2


def validate_prepared_dataset(
    prepared_root: Path,
    *,
    source_root: Path | None = None,
    selection_manifest: SourceSelectionManifest | None = None,
    selection_manifest_sha256: str | None = None,
    allow_staging_marker: bool = False,
) -> ValidationSummary:
    """Recompute prepared evidence and optionally bind it to original sources."""

    if not prepared_root.is_dir():
        raise DataValidationError(f"Prepared dataset directory does not exist: {prepared_root}")
    root_path = prepared_root / "manifest.json"
    root = _load_canonical_model(root_path, RootManifest)
    if root.split_manifests != FIXED_SPLIT_MANIFESTS:
        raise DataValidationError(
            "Split manifest locations must be exactly "
            f"{FIXED_SPLIT_MANIFESTS}, received {root.split_manifests}."
        )

    entries: list[ManifestEntry] = []
    expected_files = {"manifest.json"}
    for split in ("train", "validation", "test"):
        manifest_relative = root.split_manifests[split]
        manifest_path = _safe_prepared_path(prepared_root, manifest_relative)
        split_manifest = _load_canonical_model(manifest_path, SplitManifest)
        if split_manifest.split != split:
            raise DataValidationError(
                f"Root/split manifest disagreement for {manifest_relative}: "
                f"expected {split}, found {split_manifest.split}."
            )
        if split_manifest.entries != sorted(
            split_manifest.entries, key=lambda item: item.source_id
        ):
            raise DataValidationError(
                f"Split manifest entries are not deterministically ordered: {manifest_relative}"
            )
        if any(entry.split != split for entry in split_manifest.entries):
            raise DataValidationError(
                f"Split manifest contains an entry assigned elsewhere: {manifest_relative}"
            )
        entries.extend(split_manifest.entries)
        expected_files.add(manifest_relative)

    if len(entries) != root.source_count:
        raise DataValidationError(
            f"Root source_count={root.source_count} but split manifests contain "
            f"{len(entries)} entries."
        )
    _assert_unique((entry.source_id for entry in entries), "source_id")
    _assert_unique((entry.source_relative_path for entry in entries), "source path")
    _assert_unique((entry.rgb_output_path for entry in entries), "RGB output path")
    _assert_unique(
        (entry.grayscale_output_path for entry in entries),
        "grayscale output path",
    )
    _validate_canonical_identities_and_groups(root, entries)

    _validate_no_cross_split(entries, attribute="source_id", label="source_id")
    _validate_no_cross_split(
        entries,
        attribute="group_id",
        label="group_id",
        skip_null=True,
    )
    _validate_no_cross_split(
        entries,
        attribute="source_sha256",
        label="source SHA-256",
    )
    _validate_no_cross_split(
        entries,
        attribute="prepared_rgb_sha256",
        label="prepared RGB SHA-256",
    )
    _validate_no_cross_split(
        entries,
        attribute="prepared_grayscale_sha256",
        label="prepared grayscale SHA-256",
    )
    _validate_assignment_reconstruction(root, entries)

    files_verified = 0
    for entry in entries:
        files_verified += _validate_entry_files(prepared_root, entry)
        expected_files.add(entry.rgb_output_path)
        expected_files.add(entry.grayscale_output_path)

    source_files_verified = 0
    if source_root is not None:
        source_files_verified = _validate_source_bound_evidence(
            source_root,
            root,
            entries,
            selection_manifest,
            selection_manifest_sha256,
        )

    counts = split_counts(entries)
    recomputed_counts = SplitCounts(
        train=counts["train"],
        validation=counts["validation"],
        test=counts["test"],
    )
    if root.actual_counts != recomputed_counts:
        raise DataValidationError(f"Root actual_counts disagree with split manifests: {counts}")
    group_count = len({entry.group_id for entry in entries if entry.group_id is not None})
    if root.group_count != group_count:
        raise DataValidationError(f"Root group_count={root.group_count}, recomputed={group_count}.")

    try:
        recomputed_duplicates = duplicate_evidence(entries)
    except ValueError as exc:
        raise DataValidationError(str(exc)) from exc
    if root.duplicate_evidence != recomputed_duplicates:
        raise DataValidationError("Duplicate evidence disagrees with split manifests.")
    try:
        recomputed_near = exact_dhash_bktree_search(
            entries,
            root.preparation_configuration.near_duplicate_threshold,
        )
    except ValueError as exc:
        raise DataValidationError(str(exc)) from exc
    if (
        root.near_duplicates.source_count != len(entries)
        or root.near_duplicates.index_node_count != recomputed_near.index_node_count
        or root.near_duplicates.distance_evaluations != recomputed_near.distance_evaluations
    ):
        raise DataValidationError(
            "Near-duplicate workload evidence disagrees with the manifest source set."
        )
    if root.near_duplicates.pairs != recomputed_near.pairs:
        raise DataValidationError("Near-duplicate summary disagrees with prepared images.")
    if root.near_duplicates.threshold != root.preparation_configuration.near_duplicate_threshold:
        raise DataValidationError("Near-duplicate thresholds disagree inside root manifest.")

    recomputed_split_hash = canonical_split_hash(root, entries)
    if root.canonical_split_hash != recomputed_split_hash:
        raise DataValidationError(
            "Canonical split hash mismatch: "
            f"recorded={root.canonical_split_hash}, recomputed={recomputed_split_hash}."
        )

    actual_files: set[str] = set()
    for path in prepared_root.rglob("*"):
        if path.is_symlink():
            raise DataValidationError(f"Prepared dataset contains a symlink: {path}")
        if path.is_file():
            actual_files.add(path.relative_to(prepared_root).as_posix())
    if allow_staging_marker:
        expected_files.add(STAGING_MARKER)
    missing = expected_files - actual_files
    unexpected = actual_files - expected_files
    if missing:
        raise DataValidationError(
            f"Prepared dataset is missing expected file(s): {sorted(missing)}"
        )
    if unexpected:
        raise DataValidationError(
            f"Prepared dataset contains unexpected file(s): {sorted(unexpected)}"
        )

    return ValidationSummary(
        preparation_algorithm_version=root.preparation_algorithm_version,
        canonical_split_hash=root.canonical_split_hash,
        source_count=root.source_count,
        actual_counts=root.actual_counts,
        files_verified=files_verified + 4,
        source_verified=source_root is not None,
        source_files_verified=source_files_verified,
        selection_bound=root.source_selection is not None,
        selection_verified=(
            root.source_selection is not None
            and source_root is not None
            and selection_manifest is not None
            and selection_manifest_sha256 is not None
        ),
        assignment_verified=True,
    )


__all__ = [
    "DataValidationError",
    "validate_prepared_dataset",
]
