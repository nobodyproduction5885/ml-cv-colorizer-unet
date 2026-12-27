"""Non-destructive deterministic preparation of local RGB image collections."""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from dataset import SUPPORTED_IMAGE_SUFFIXES
from image_colorizer.atomic_publication import (
    cleanup_owned_staging,
    create_owned_staging,
    output_path_lexists,
    publish_staging_no_replace,
)

from .algorithms import (
    duplicate_evidence,
    image_dhash,
    split_counts,
    validate_near_duplicate_workload,
)
from .canonical import (
    canonical_split_hash,
    sha256_bytes,
    write_canonical_json,
)
from .near_duplicate_index import exact_dhash_bktree_search
from .schemas import (
    PREPARATION_ALGORITHM_VERSION,
    ManifestEntry,
    NearDuplicateSummary,
    PreparationConfiguration,
    RootManifest,
    SourceMetadata,
    SplitCounts,
    SplitManifest,
    SplitName,
    SplitRatios,
    normalize_relative_posix_path,
)
from .selection_schemas import SourceSelectionBinding, SourceSelectionManifest
from .source_selection import SourceSelectionError, validate_source_selection

STAGING_MARKER = ".image-colorizer-staging-owner.json"
SPLIT_ORDER: tuple[SplitName, ...] = ("train", "validation", "test")
FailureHook = Callable[[str], None]


class DataPreparationError(RuntimeError):
    """Raised when source discovery or atomic preparation cannot complete."""


@dataclass(frozen=True)
class DiscoveredSource:
    """Validated source identity and deterministic prepared-content evidence."""

    path: Path
    relative_path: str
    source_id: str
    group_id: str | None
    source_sha256: str
    prepared_rgb_sha256: str
    prepared_grayscale_sha256: str
    width: int
    height: int
    image_fingerprint: str


@dataclass(frozen=True)
class SourceByteSnapshot:
    """Evidence derived from one immutable in-memory source-byte snapshot."""

    source_sha256: str
    rgb_bytes: bytes
    grayscale_bytes: bytes
    width: int
    height: int
    image_fingerprint: str


class SplitSourceEvidence(Protocol):
    """Minimum canonical evidence required to reconstruct split units."""

    @property
    def source_id(self) -> str: ...

    @property
    def group_id(self) -> str | None: ...

    @property
    def source_sha256(self) -> str: ...

    @property
    def prepared_rgb_sha256(self) -> str: ...

    @property
    def prepared_grayscale_sha256(self) -> str: ...


@dataclass(frozen=True)
class SplitUnit:
    """A transitive group/duplicate unit that must stay in one split."""

    identity: str
    member_indexes: tuple[int, ...]

    @property
    def image_count(self) -> int:
        return len(self.member_indexes)


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def load_source_metadata(path: Path) -> SourceMetadata:
    """Load strict operator-supplied provenance from JSON."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return SourceMetadata.model_validate(raw)
    except FileNotFoundError as exc:
        raise DataPreparationError(f"Metadata file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataPreparationError(f"Metadata JSON is invalid: {exc}") from exc
    except ValidationError as exc:
        raise DataPreparationError(f"Metadata validation failed: {exc}") from exc


def stable_source_id(relative_path: str) -> str:
    """Derive the canonical readable source identity from its normalized path."""

    stem = Path(relative_path).stem
    readable = re.sub(
        r"[^a-z0-9]+",
        "-",
        unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode().lower(),
    ).strip("-")
    readable = (readable or "image")[:48].rstrip("-")
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]
    return f"{readable}-{digest}"


def source_byte_snapshot(source_bytes: bytes, source_label: str) -> SourceByteSnapshot:
    """Decode and prepare evidence from the exact bytes whose hash is recorded."""

    if not source_bytes:
        raise DataPreparationError(f"Source file is empty: {source_label}")
    try:
        with Image.open(io.BytesIO(source_bytes)) as opened:
            opened.load()
            rgb = opened.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise DataPreparationError(
            f"Unable to decode source image '{source_label}': {exc}"
        ) from exc

    rgb_buffer = io.BytesIO()
    rgb.save(
        rgb_buffer,
        format="PNG",
        compress_level=9,
        optimize=False,
    )
    rgb_bytes = rgb_buffer.getvalue()

    with Image.open(io.BytesIO(rgb_bytes)) as reopened:
        reopened.load()
        prepared_rgb = reopened.convert("RGB")
    grayscale = prepared_rgb.convert("L")
    grayscale_buffer = io.BytesIO()
    grayscale.save(
        grayscale_buffer,
        format="PNG",
        compress_level=9,
        optimize=False,
    )
    return SourceByteSnapshot(
        source_sha256=sha256_bytes(source_bytes),
        rgb_bytes=rgb_bytes,
        grayscale_bytes=grayscale_buffer.getvalue(),
        width=prepared_rgb.width,
        height=prepared_rgb.height,
        image_fingerprint=image_dhash(prepared_rgb),
    )


def validate_unique_normalized_paths(paths: list[str]) -> None:
    """Reject normalized and case-fold identity ambiguity."""

    exact: set[str] = set()
    folded: dict[str, str] = {}
    for raw in paths:
        normalized = normalize_relative_posix_path(raw)
        if normalized in exact:
            raise DataPreparationError(f"Duplicate normalized source path: {normalized!r}.")
        casefolded = normalized.casefold()
        if casefolded in folded and folded[casefolded] != normalized:
            raise DataPreparationError(
                "Case-fold-colliding source paths are not portable: "
                f"{folded[casefolded]!r} and {normalized!r}."
            )
        exact.add(normalized)
        folded[casefolded] = normalized


def discover_sources(
    source_root: Path,
    metadata: SourceMetadata,
    *,
    selected_paths: set[str] | None = None,
) -> list[DiscoveredSource]:
    """Discover, decode, hash, and identify source images deterministically."""

    if not source_root.is_dir():
        raise DataPreparationError(f"Source directory does not exist: {source_root}")
    resolved_root = source_root.resolve()
    candidates: list[tuple[str, Path]] = []

    for candidate in source_root.rglob("*"):
        if candidate.is_symlink():
            try:
                resolved_candidate = candidate.resolve(strict=True)
            except OSError as exc:
                raise DataPreparationError(f"Unreadable symlink '{candidate}': {exc}") from exc
            if not resolved_candidate.is_relative_to(resolved_root):
                raise DataPreparationError(
                    f"Symlink escapes the source root and is not allowed: {candidate}"
                )
        if not candidate.is_file():
            continue
        relative = normalize_relative_posix_path(candidate.relative_to(source_root).as_posix())
        if candidate.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue
        if selected_paths is not None and relative not in selected_paths:
            continue
        candidates.append((relative, candidate))

    candidates.sort(key=lambda item: item[0])
    if not candidates:
        raise DataPreparationError(f"No supported source images found in: {source_root}")
    validate_unique_normalized_paths([relative for relative, _ in candidates])

    sources: list[DiscoveredSource] = []
    source_ids: set[str] = set()
    for relative, candidate in candidates:
        try:
            source_bytes = candidate.read_bytes()
        except OSError as exc:
            raise DataPreparationError(f"Unable to read source file '{relative}': {exc}") from exc
        try:
            snapshot = source_byte_snapshot(source_bytes, relative)
        except DataPreparationError:
            continue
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
    if not sources:
        raise DataPreparationError(f"No decodable supported source images found in: {source_root}")
    accepted_paths = {source.relative_path for source in sources}
    unknown_mappings = set(metadata.source_to_group_mapping) - accepted_paths
    if unknown_mappings:
        unknown = ", ".join(sorted(unknown_mappings))
        raise DataPreparationError(f"Group mapping refers to unavailable source path(s): {unknown}")
    return sources


def _union_equivalent_members(
    union_find: _UnionFind,
    sources: Sequence[SplitSourceEvidence],
    *,
    identity_name: str,
    identity_getter: Callable[[SplitSourceEvidence], str | None],
    reject_conflicting_groups: bool,
) -> None:
    members_by_identity: dict[str, list[int]] = defaultdict(list)
    for index, source in enumerate(sources):
        identity = identity_getter(source)
        if identity is not None:
            members_by_identity[identity].append(index)

    for identity, indexes in members_by_identity.items():
        groups: set[str] = set()
        for index in indexes:
            group_id = sources[index].group_id
            if group_id is not None:
                groups.add(group_id)
        if reject_conflicting_groups and len(groups) > 1:
            raise DataPreparationError(
                f"{identity_name} {identity} has conflicting explicit group assignments: "
                f"{sorted(groups)}"
            )
        first = indexes[0]
        for index in indexes[1:]:
            union_find.union(first, index)


def build_split_units(sources: Sequence[SplitSourceEvidence]) -> list[SplitUnit]:
    """Merge groups and all exact source/prepared identities transitively."""

    union_find = _UnionFind(len(sources))
    _union_equivalent_members(
        union_find,
        sources,
        identity_name="group ID",
        identity_getter=lambda source: source.group_id,
        reject_conflicting_groups=False,
    )
    _union_equivalent_members(
        union_find,
        sources,
        identity_name="exact source hash",
        identity_getter=lambda source: source.source_sha256,
        reject_conflicting_groups=True,
    )
    _union_equivalent_members(
        union_find,
        sources,
        identity_name="prepared RGB hash",
        identity_getter=lambda source: source.prepared_rgb_sha256,
        reject_conflicting_groups=True,
    )
    _union_equivalent_members(
        union_find,
        sources,
        identity_name="prepared grayscale hash",
        identity_getter=lambda source: source.prepared_grayscale_sha256,
        reject_conflicting_groups=True,
    )

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(sources)):
        components[union_find.find(index)].append(index)

    units: list[SplitUnit] = []
    for indexes in components.values():
        ordered_indexes = tuple(sorted(indexes, key=lambda item: sources[item].source_id))
        semantic_identity = "\0".join(
            [
                *(f"group:{sources[index].group_id}" for index in ordered_indexes),
                *(f"source:{sources[index].source_id}" for index in ordered_indexes),
                *(f"bytes:{sources[index].source_sha256}" for index in ordered_indexes),
                *(f"rgb:{sources[index].prepared_rgb_sha256}" for index in ordered_indexes),
                *(
                    f"grayscale:{sources[index].prepared_grayscale_sha256}"
                    for index in ordered_indexes
                ),
            ]
        )
        units.append(
            SplitUnit(
                identity=hashlib.sha256(semantic_identity.encode("utf-8")).hexdigest(),
                member_indexes=ordered_indexes,
            )
        )
    return sorted(units, key=lambda item: item.identity)


def assign_split_units(
    units: list[SplitUnit],
    *,
    seed: int,
    ratios: SplitRatios,
) -> dict[int, SplitName]:
    """Assign stable units greedily toward requested image counts."""

    if seed < 0:
        raise DataPreparationError("Seed must be non-negative.")
    if not units:
        raise DataPreparationError("At least one independent split unit is required.")

    ordered = sorted(
        units,
        key=lambda unit: (
            hashlib.sha256(
                (f"{PREPARATION_ALGORITHM_VERSION}\0{seed}\0{unit.identity}").encode()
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
    targets = {split: ratio_values[split] * total_images for split in SPLIT_ORDER}
    counts: dict[SplitName, int] = dict.fromkeys(SPLIT_ORDER, 0)
    required = [split for split in SPLIT_ORDER if ratio_values[split] > 0.0]
    assignments: dict[int, SplitName] = {}

    for unit_index, unit in enumerate(ordered):
        remaining_units = len(ordered) - unit_index
        empty_required = [split for split in required if counts[split] == 0]
        if remaining_units == len(empty_required) and empty_required:
            selected = empty_required[0]
        else:
            selected = max(
                SPLIT_ORDER,
                key=lambda split: (
                    targets[split] - counts[split],
                    -SPLIT_ORDER.index(split),
                ),
            )
        for member_index in unit.member_indexes:
            assignments[member_index] = selected
        counts[selected] += unit.image_count
    return assignments


def resolve_code_sha(
    expected_root: Path | None = None,
    *,
    git_executable: str = "git",
) -> str | None:
    """Return source-checkout HEAD only when Git proves the exact expected root.

    Installed wheels do not embed build provenance. They therefore return
    ``None`` even when ``site-packages`` happens to be nested beneath an
    unrelated Git repository.
    """

    repository = (
        expected_root.resolve()
        if expected_root is not None
        else Path(__file__).resolve().parents[2]
    )
    if not (
        (repository / "pyproject.toml").is_file()
        and (repository / "image_colorizer").is_dir()
        and (repository / ".git").exists()
    ):
        return None
    try:
        top_level_result = subprocess.run(
            [git_executable, "rev-parse", "--show-toplevel"],
            cwd=repository,
            capture_output=True,
            check=True,
            text=True,
        )
        head_result = subprocess.run(
            [git_executable, "rev-parse", "HEAD"],
            cwd=repository,
            capture_output=True,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    try:
        top_level = Path(top_level_result.stdout.strip()).resolve()
    except OSError:
        return None
    if top_level != repository:
        return None
    candidate = head_result.stdout.strip().lower()
    return candidate if re.fullmatch(r"[0-9a-f]{40}", candidate) else None


def _build_entries(
    staging: Path,
    sources: list[DiscoveredSource],
    assignments: dict[int, SplitName],
    failure_hook: FailureHook | None,
) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    for index, source in enumerate(sources):
        split = assignments[index]
        rgb_relative = f"{split}/{source.source_id}_after.png"
        grayscale_relative = f"{split}/{source.source_id}_before.png"
        rgb_path = staging / Path(rgb_relative)
        grayscale_path = staging / Path(grayscale_relative)
        rgb_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            current_bytes = source.path.read_bytes()
        except OSError as exc:
            raise DataPreparationError(
                f"Unable to re-read source file '{source.relative_path}': {exc}"
            ) from exc
        snapshot = source_byte_snapshot(current_bytes, source.relative_path)
        if (
            snapshot.source_sha256 != source.source_sha256
            or sha256_bytes(snapshot.rgb_bytes) != source.prepared_rgb_sha256
            or sha256_bytes(snapshot.grayscale_bytes) != source.prepared_grayscale_sha256
            or (snapshot.width, snapshot.height, snapshot.image_fingerprint)
            != (source.width, source.height, source.image_fingerprint)
        ):
            raise DataPreparationError(
                f"Source byte snapshot changed during preparation: {source.relative_path}"
            )
        rgb_path.write_bytes(snapshot.rgb_bytes)
        grayscale_path.write_bytes(snapshot.grayscale_bytes)

        with Image.open(rgb_path) as rgb_check:
            rgb_check.load()
            if rgb_check.mode != "RGB":
                raise DataPreparationError(f"Prepared RGB mode mismatch: {rgb_relative}")
        with Image.open(grayscale_path) as grayscale_check:
            grayscale_check.load()
            if grayscale_check.mode != "L":
                raise DataPreparationError(
                    f"Prepared grayscale mode mismatch: {grayscale_relative}"
                )

        entries.append(
            ManifestEntry(
                source_id=source.source_id,
                group_id=source.group_id,
                source_relative_path=source.relative_path,
                source_sha256=source.source_sha256,
                prepared_rgb_sha256=sha256_bytes(rgb_path.read_bytes()),
                prepared_grayscale_sha256=sha256_bytes(grayscale_path.read_bytes()),
                width=source.width,
                height=source.height,
                split=split,
                rgb_output_path=rgb_relative,
                grayscale_output_path=grayscale_relative,
                image_fingerprint=source.image_fingerprint,
            )
        )
        if failure_hook is not None:
            failure_hook("pair-written")
    return sorted(entries, key=lambda item: item.source_id)


def _create_manifest(
    *,
    metadata: SourceMetadata,
    ratios: SplitRatios,
    seed: int,
    threshold: int,
    entries: list[ManifestEntry],
    source_selection: SourceSelectionBinding | None,
) -> RootManifest:
    counts = split_counts(entries)
    duplicates = duplicate_evidence(entries)
    near = exact_dhash_bktree_search(entries, threshold)
    group_count = len({entry.group_id for entry in entries if entry.group_id is not None})
    placeholder_hash = "0" * 64
    manifest = RootManifest(
        source_metadata=metadata,
        source_selection=source_selection,
        preparation_configuration=PreparationConfiguration(near_duplicate_threshold=threshold),
        seed=seed,
        requested_ratios=ratios,
        actual_counts=SplitCounts(
            train=counts["train"],
            validation=counts["validation"],
            test=counts["test"],
        ),
        source_count=len(entries),
        group_count=group_count,
        duplicate_evidence=duplicates,
        near_duplicates=NearDuplicateSummary(
            threshold=threshold,
            source_count=len(entries),
            index_node_count=near.index_node_count,
            distance_evaluations=near.distance_evaluations,
            pairs=near.pairs,
        ),
        code_sha=resolve_code_sha(),
        split_manifests={
            "train": "manifests/train.json",
            "validation": "manifests/validation.json",
            "test": "manifests/test.json",
        },
        canonical_split_hash=placeholder_hash,
    )
    manifest.canonical_split_hash = canonical_split_hash(manifest, entries)
    return manifest


def _write_manifests(
    staging: Path,
    manifest: RootManifest,
    entries: list[ManifestEntry],
) -> None:
    for split in SPLIT_ORDER:
        split_entries = [entry for entry in entries if entry.split == split]
        write_canonical_json(
            staging / manifest.split_manifests[split],
            SplitManifest(split=split, entries=split_entries),
        )
    write_canonical_json(staging / "manifest.json", manifest)


def verify_source_snapshot(
    source_root: Path,
    metadata: SourceMetadata,
    expected_sources: Sequence[DiscoveredSource],
    *,
    selected_paths: set[str] | None = None,
) -> None:
    """Rediscover and compare the complete source set immediately before publish."""

    current_sources = discover_sources(source_root, metadata, selected_paths=selected_paths)
    expected_by_path = {source.relative_path: source for source in expected_sources}
    current_by_path = {source.relative_path: source for source in current_sources}
    expected_paths = set(expected_by_path)
    current_paths = set(current_by_path)
    if current_paths != expected_paths:
        added = sorted(current_paths - expected_paths)
        removed_or_renamed = sorted(expected_paths - current_paths)
        raise DataPreparationError(
            "Source file set changed during preparation: "
            f"added={added}, removed_or_renamed={removed_or_renamed}."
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
    for relative_path in sorted(expected_paths):
        expected = expected_by_path[relative_path]
        current = current_by_path[relative_path]
        if any(getattr(expected, field) != getattr(current, field) for field in evidence_fields):
            raise DataPreparationError(
                f"Source byte snapshot changed during preparation: {relative_path}"
            )


def prepare_dataset(
    *,
    source_root: Path,
    metadata: SourceMetadata,
    output_root: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    near_duplicate_threshold: int,
    selection_manifest: SourceSelectionManifest | None = None,
    selection_manifest_sha256: str | None = None,
    _failure_hook: FailureHook | None = None,
) -> RootManifest:
    """Prepare and atomically publish a deterministic paired PNG dataset."""

    try:
        ratios = SplitRatios(
            train=train_ratio,
            validation=validation_ratio,
            test=test_ratio,
        )
        configuration = PreparationConfiguration(near_duplicate_threshold=near_duplicate_threshold)
    except ValidationError as exc:
        raise DataPreparationError(f"Preparation configuration is invalid: {exc}") from exc

    if output_path_lexists(output_root):
        raise DataPreparationError(f"Refusing to use an existing output path: {output_root}")
    resolved_source = source_root.resolve()
    resolved_output = output_root.resolve()
    if resolved_output == resolved_source or resolved_output.is_relative_to(resolved_source):
        raise DataPreparationError("Output directory must not be inside the source directory.")

    source_selection_binding: SourceSelectionBinding | None = None
    selected_paths: set[str] | None = None
    effective_metadata = metadata
    if selection_manifest is not None:
        if selection_manifest_sha256 is None:
            raise DataPreparationError(
                "selection_manifest_sha256 is required with a source selection."
            )
        try:
            validate_source_selection(source_root, selection_manifest)
        except SourceSelectionError as exc:
            raise DataPreparationError(f"Source selection validation failed: {exc}") from exc
        selected_paths = set(selection_manifest.selected_normalized_paths)
        combined_groups = dict(metadata.source_to_group_mapping)
        for path, group_id in selection_manifest.selected_to_group_mapping.items():
            previous = combined_groups.setdefault(path, group_id)
            if previous != group_id:
                raise DataPreparationError(f"Conflicting source-selection group for {path!r}.")
        effective_metadata = metadata.model_copy(
            update={"source_to_group_mapping": dict(sorted(combined_groups.items()))}
        )
        source_selection_binding = SourceSelectionBinding(
            selection_manifest_sha256=selection_manifest_sha256,
            original_source_root_identity=selection_manifest.original_source_root_identity,
            selected_set_hash=selection_manifest.selected_set_hash,
            selected_file_count=selection_manifest.selected_file_count,
            excluded_file_count=selection_manifest.excluded_file_count,
            pair_audit_summary=selection_manifest.pair_audit_summary,
        )
    elif selection_manifest_sha256 is not None:
        raise DataPreparationError(
            "selection_manifest_sha256 cannot be supplied without a source selection."
        )

    sources = discover_sources(source_root, effective_metadata, selected_paths=selected_paths)
    try:
        validate_near_duplicate_workload(len(sources))
    except ValueError as exc:
        raise DataPreparationError(str(exc)) from exc
    units = build_split_units(sources)
    assignments = assign_split_units(units, seed=seed, ratios=ratios)

    output_parent = output_root.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    owned_staging = create_owned_staging(
        output_root,
        prefix=".image-colorizer-staging-",
        marker_name=STAGING_MARKER,
    )
    staging = owned_staging.path
    marker = owned_staging.marker_path

    try:
        if _failure_hook is not None:
            _failure_hook("staging-created")
        entries = _build_entries(staging, sources, assignments, _failure_hook)
        manifest = _create_manifest(
            metadata=effective_metadata,
            ratios=ratios,
            seed=seed,
            threshold=configuration.near_duplicate_threshold,
            entries=entries,
            source_selection=source_selection_binding,
        )
        _write_manifests(staging, manifest, entries)
        if _failure_hook is not None:
            _failure_hook("manifests-written")

        from .validation import validate_prepared_dataset

        validate_prepared_dataset(
            staging,
            source_root=source_root,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_manifest_sha256,
            allow_staging_marker=True,
        )
        if _failure_hook is not None:
            _failure_hook("staged-validated")

        if selection_manifest is not None:
            try:
                validate_source_selection(source_root, selection_manifest)
            except SourceSelectionError as exc:
                raise DataPreparationError(
                    f"Source selection changed during preparation: {exc}"
                ) from exc
        verify_source_snapshot(
            source_root,
            effective_metadata,
            sources,
            selected_paths=selected_paths,
        )
        if _failure_hook is not None:
            _failure_hook("before-publication")
        if selection_manifest is not None:
            try:
                validate_source_selection(source_root, selection_manifest)
            except SourceSelectionError as exc:
                raise DataPreparationError(
                    f"Source selection changed before publication: {exc}"
                ) from exc
        verify_source_snapshot(
            source_root,
            effective_metadata,
            sources,
            selected_paths=selected_paths,
        )
        if output_path_lexists(output_root):
            raise DataPreparationError(
                f"Output destination appeared during preparation: {output_root}"
            )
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
        return manifest
    except Exception as exc:
        cleanup_owned_staging(owned_staging, output_parent)
        if isinstance(exc, DataPreparationError):
            raise
        from .validation import DataValidationError

        if isinstance(exc, DataValidationError):
            raise DataPreparationError(f"Prepared dataset validation failed: {exc}") from exc
        raise DataPreparationError(f"Preparation failed before publication: {exc}") from exc


__all__ = [
    "STAGING_MARKER",
    "DataPreparationError",
    "DiscoveredSource",
    "SourceByteSnapshot",
    "assign_split_units",
    "build_split_units",
    "discover_sources",
    "load_source_metadata",
    "output_path_lexists",
    "prepare_dataset",
    "publish_staging_no_replace",
    "resolve_code_sha",
    "source_byte_snapshot",
    "stable_source_id",
    "validate_unique_normalized_paths",
    "verify_source_snapshot",
]
