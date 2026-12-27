"""Deterministic audit and selection of authoritative color targets."""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import cast

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from dataset import SUPPORTED_IMAGE_SUFFIXES

from .canonical import canonical_json_bytes, sha256_bytes, write_canonical_json
from .schemas import normalize_relative_posix_path
from .selection_schemas import (
    CHROMA_PIXEL_DIFFERENCE_THRESHOLD,
    GRAYSCALE_AGREEMENT_MAE_LIMIT,
    LOW_CHROMA_PIXEL_PERCENT_THRESHOLD,
    LOW_CHROMA_SCORE_THRESHOLD,
    ChromaSuitability,
    ExcludedSelectionFile,
    PairAuditRecord,
    PairAuditSummary,
    PairResolution,
    PairStatus,
    SelectionFileEvidence,
    SelectionReason,
    SourceSelectionManifest,
    SuitabilityClassification,
)


class SourceSelectionError(RuntimeError):
    """Raised when source selection cannot be proven from the original tree."""


def _pixel_hash(image: Image.Image) -> str:
    digest = hashlib.sha256()
    digest.update(image.mode.encode("ascii"))
    digest.update(b"\0")
    digest.update(f"{image.width}x{image.height}".encode("ascii"))
    digest.update(b"\0")
    digest.update(image.tobytes())
    return digest.hexdigest()


def chroma_suitability(image: Image.Image) -> ChromaSuitability:
    """Return deterministic RGB channel-difference evidence."""

    rgb = image.convert("RGB")
    pixels = rgb.width * rgb.height
    rg = rb = gb = exceeding = 0
    pixel_data = cast(Iterable[tuple[int, int, int]], rgb.getdata())
    for red, green, blue in pixel_data:
        delta_rg = abs(red - green)
        delta_rb = abs(red - blue)
        delta_gb = abs(green - blue)
        rg += delta_rg
        rb += delta_rb
        gb += delta_gb
        if max(delta_rg, delta_rb, delta_gb) >= CHROMA_PIXEL_DIFFERENCE_THRESHOLD:
            exceeding += 1
    mean_rg = round(rg / pixels, 6)
    mean_rb = round(rb / pixels, 6)
    mean_gb = round(gb / pixels, 6)
    score = round((rg + rb + gb) / (pixels * 3 * 255), 9)
    percentage = round(exceeding * 100 / pixels, 6)
    exact = rg == 0 and rb == 0 and gb == 0
    if exact:
        classification: SuitabilityClassification = "EXACT_GRAYSCALE_TARGET"
    elif score < LOW_CHROMA_SCORE_THRESHOLD and percentage < LOW_CHROMA_PIXEL_PERCENT_THRESHOLD:
        classification = "LOW_CHROMA_TARGET"
    else:
        classification = "COLOR_TARGET"
    return ChromaSuitability(
        exact_grayscale=exact,
        mean_abs_r_minus_g=mean_rg,
        mean_abs_r_minus_b=mean_rb,
        mean_abs_g_minus_b=mean_gb,
        normalized_chroma_score=score,
        pixels_exceeding_threshold_percent=percentage,
        classification=classification,
    )


def _all_file_evidence(source_root: Path) -> list[SelectionFileEvidence]:
    if not source_root.is_dir():
        raise SourceSelectionError(f"Source directory does not exist: {source_root}")
    evidence: list[SelectionFileEvidence] = []
    for path in sorted(
        (item for item in source_root.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(source_root).as_posix(),
    ):
        relative = normalize_relative_posix_path(path.relative_to(source_root).as_posix())
        source_bytes = path.read_bytes()
        source_hash = sha256_bytes(source_bytes)
        supported = path.suffix.casefold() in SUPPORTED_IMAGE_SUFFIXES
        if not supported:
            evidence.append(
                SelectionFileEvidence(
                    relative_path=relative,
                    source_sha256=source_hash,
                    supported_image=False,
                    decoded=False,
                )
            )
            continue
        try:
            with Image.open(io.BytesIO(source_bytes)) as opened:
                image_format = opened.format or "UNKNOWN"
                source_mode = opened.mode
                opened.seek(0)
                opened.load()
                rgb = opened.convert("RGB")
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            evidence.append(
                SelectionFileEvidence(
                    relative_path=relative,
                    source_sha256=source_hash,
                    supported_image=True,
                    decoded=False,
                    decode_error=type(exc).__name__,
                )
            )
            continue
        grayscale = rgb.convert("L")
        evidence.append(
            SelectionFileEvidence(
                relative_path=relative,
                source_sha256=source_hash,
                supported_image=True,
                decoded=True,
                image_format=image_format,
                source_mode=source_mode,
                width=rgb.width,
                height=rgb.height,
                decoded_rgb_sha256=_pixel_hash(rgb),
                prepared_grayscale_sha256=_pixel_hash(grayscale),
                chroma=chroma_suitability(rgb),
            )
        )
    if not evidence:
        raise SourceSelectionError("Source tree contains no files.")
    return evidence


def _source_root_identity(evidence: list[SelectionFileEvidence]) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            [
                {
                    "relative_path": item.relative_path,
                    "source_sha256": item.source_sha256,
                }
                for item in evidence
            ]
        )
    )


def _role_identity(relative: str) -> tuple[str | None, str | None, str | None]:
    """Return role, strict identity, and path-independent fallback identity."""

    path = PurePosixPath(relative)
    parts = list(path.parts)
    stem = path.stem
    suffix_match = re.fullmatch(r"(?is)(.+?)(?:[_-])(before|after)", stem)
    filename_role: str | None = None
    identity_stem = stem
    if suffix_match:
        identity_stem = suffix_match.group(1)
        filename_role = suffix_match.group(2).casefold()
    directory_indexes = [
        index for index, part in enumerate(parts[:-1]) if part.casefold() in {"before", "after"}
    ]
    directory_role: str | None = None
    identity_parts = parts[:-1]
    if len(directory_indexes) == 1:
        index = directory_indexes[0]
        directory_role = parts[index].casefold()
        identity_parts = parts[:index] + parts[index + 1 : -1]
    roles = {role for role in (filename_role, directory_role) if role is not None}
    if not roles:
        return None, None, None
    role = roles.pop() if len(roles) == 1 else "ambiguous"
    normalized_stem = identity_stem.casefold()
    strict = "/".join([*(part.casefold() for part in identity_parts), normalized_stem])
    fallback = normalized_stem
    return role, strict, fallback


def _grayscale_agreement(before_path: Path, after_path: Path) -> float:
    with Image.open(before_path) as before_opened, Image.open(after_path) as after_opened:
        before = before_opened.convert("L")
        after = after_opened.convert("RGB").convert("L")
        total = sum(
            abs(left - right) for left, right in zip(before.tobytes(), after.tobytes(), strict=True)
        )
    return float(round(total / (before.width * before.height), 6))


def _pair_record(
    source_root: Path,
    identity: str,
    before: list[SelectionFileEvidence],
    after: list[SelectionFileEvidence],
    resolution: PairResolution | None,
) -> PairAuditRecord:
    before_paths = sorted(item.relative_path for item in before)
    after_paths = sorted(item.relative_path for item in after)
    pair_id = sha256_bytes(
        canonical_json_bytes({"identity": identity, "before": before_paths, "after": after_paths})
    )
    status: PairStatus = "AMBIGUOUS_PAIR"
    grayscale_mae: float | None = None
    agrees: bool | None = None
    if len(before) == 1 and not after:
        status = "ORPHAN_BEFORE"
    elif len(after) == 1 and not before:
        status = "ORPHAN_AFTER"
    elif len(before) == 1 and len(after) == 1:
        pair_before, pair_after = before[0], after[0]
        if not pair_before.decoded or not pair_after.decoded:
            status = "CORRUPT_SOURCE"
        elif (pair_before.width, pair_before.height) != (
            pair_after.width,
            pair_after.height,
        ):
            status = "DIMENSION_MISMATCH"
        elif pair_before.chroma is None or not pair_before.chroma.exact_grayscale:
            status = "BEFORE_NOT_GRAYSCALE"
        elif pair_after.chroma is None or pair_after.chroma.exact_grayscale:
            status = "AFTER_NOT_COLOR_TARGET"
        else:
            grayscale_mae = _grayscale_agreement(
                source_root / pair_before.relative_path,
                source_root / pair_after.relative_path,
            )
            agrees = grayscale_mae <= GRAYSCALE_AGREEMENT_MAE_LIMIT
            status = "VALID_PAIR" if agrees else "GRAYSCALE_MISMATCH"
    single_before = before[0] if len(before) == 1 else None
    single_after = after[0] if len(after) == 1 else None
    return PairAuditRecord(
        pair_id=pair_id,
        identity_key=identity,
        before_relative_paths=before_paths,
        after_relative_paths=after_paths,
        before_dimensions=(
            (cast(int, single_before.width), cast(int, single_before.height))
            if single_before and single_before.decoded
            else None
        ),
        after_dimensions=(
            (cast(int, single_after.width), cast(int, single_after.height))
            if single_after and single_after.decoded
            else None
        ),
        before_mode=single_before.source_mode if single_before else None,
        after_mode=single_after.source_mode if single_after else None,
        before_source_sha256=single_before.source_sha256 if single_before else None,
        after_source_sha256=single_after.source_sha256 if single_after else None,
        before_decoded_rgb_sha256=(single_before.decoded_rgb_sha256 if single_before else None),
        after_decoded_rgb_sha256=(single_after.decoded_rgb_sha256 if single_after else None),
        before_exact_grayscale=(
            single_before.chroma.exact_grayscale if single_before and single_before.chroma else None
        ),
        after_has_measurable_chroma=(
            not single_after.chroma.exact_grayscale
            if single_after and single_after.chroma
            else None
        ),
        grayscale_agreement_mae=grayscale_mae,
        grayscale_agrees=agrees,
        status=status,
        reviewed_resolution=resolution,
    )


def _pair_records(
    source_root: Path,
    evidence: list[SelectionFileEvidence],
    resolutions: dict[str, PairResolution],
) -> list[PairAuditRecord]:
    strict: dict[str, dict[str, list[SelectionFileEvidence]]] = defaultdict(
        lambda: {"before": [], "after": [], "ambiguous": []}
    )
    fallback: dict[str, str] = {}
    for item in evidence:
        if not item.supported_image:
            continue
        role, identity, fallback_identity = _role_identity(item.relative_path)
        if role is None or identity is None or fallback_identity is None:
            continue
        strict[identity][role].append(item)
        fallback[identity] = fallback_identity

    # Merge only collision-free complementary filename/directory-role identities.
    unmatched_before = [
        key
        for key, roles in strict.items()
        if len(roles["before"]) == 1 and not roles["after"] and not roles["ambiguous"]
    ]
    unmatched_after = [
        key
        for key, roles in strict.items()
        if len(roles["after"]) == 1 and not roles["before"] and not roles["ambiguous"]
    ]
    before_by_fallback: dict[str, list[str]] = defaultdict(list)
    after_by_fallback: dict[str, list[str]] = defaultdict(list)
    for key in unmatched_before:
        before_by_fallback[fallback[key]].append(key)
    for key in unmatched_after:
        after_by_fallback[fallback[key]].append(key)
    for fallback_key in sorted(set(before_by_fallback) & set(after_by_fallback)):
        before_keys = before_by_fallback[fallback_key]
        after_keys = after_by_fallback[fallback_key]
        if len(before_keys) == len(after_keys) == 1:
            left_key, right_key = before_keys[0], after_keys[0]
            merged = f"global/{fallback_key}"
            strict[merged]["before"] = strict[left_key]["before"]
            strict[merged]["after"] = strict[right_key]["after"]
            del strict[left_key]
            del strict[right_key]

    provisional = [
        _pair_record(
            source_root,
            identity,
            roles["before"] + roles["ambiguous"],
            roles["after"] + roles["ambiguous"],
            None,
        )
        for identity, roles in sorted(strict.items())
    ]
    return [
        record.model_copy(update={"reviewed_resolution": resolutions.get(record.pair_id)})
        for record in provisional
    ]


def _summary(records: list[PairAuditRecord]) -> PairAuditSummary:
    counts = Counter(record.status for record in records)
    resolved = sum(record.reviewed_resolution is not None for record in records)
    unresolved = sum(
        record.status != "VALID_PAIR" and record.reviewed_resolution is None for record in records
    )
    return PairAuditSummary(
        before_role_count=sum(len(record.before_relative_paths) for record in records),
        after_role_count=sum(len(record.after_relative_paths) for record in records),
        valid_pair_count=counts["VALID_PAIR"],
        orphan_before_count=counts["ORPHAN_BEFORE"],
        orphan_after_count=counts["ORPHAN_AFTER"],
        ambiguous_pair_count=counts["AMBIGUOUS_PAIR"],
        dimension_mismatch_count=counts["DIMENSION_MISMATCH"],
        before_not_grayscale_count=counts["BEFORE_NOT_GRAYSCALE"],
        after_not_color_target_count=counts["AFTER_NOT_COLOR_TARGET"],
        grayscale_mismatch_count=counts["GRAYSCALE_MISMATCH"],
        corrupt_pair_count=counts["CORRUPT_SOURCE"],
        reviewed_resolution_count=resolved,
        unresolved_invalid_pair_count=unresolved,
    )


def create_source_selection(
    source_root: Path,
    *,
    reviewed_include_paths: list[str] | None = None,
    reviewed_exclude_paths: list[str] | None = None,
    reviewed_pair_resolutions: dict[str, PairResolution] | None = None,
    reviewed_group_mapping: dict[str, str] | None = None,
) -> SourceSelectionManifest:
    """Audit a complete source tree and derive its authoritative target set."""

    include = sorted(normalize_relative_posix_path(path) for path in (reviewed_include_paths or []))
    exclude = sorted(normalize_relative_posix_path(path) for path in (reviewed_exclude_paths or []))
    if set(include) & set(exclude):
        raise SourceSelectionError("A path cannot be both reviewed-included and excluded.")
    resolutions = dict(sorted((reviewed_pair_resolutions or {}).items()))
    reviewed_groups = dict(
        sorted(
            (
                normalize_relative_posix_path(path),
                group_id,
            )
            for path, group_id in (reviewed_group_mapping or {}).items()
        )
    )
    evidence = _all_file_evidence(source_root)
    by_path = {item.relative_path: item for item in evidence}
    unknown = (set(include) | set(exclude) | set(reviewed_groups)) - set(by_path)
    if unknown:
        raise SourceSelectionError(f"Reviewed paths are absent from source: {sorted(unknown)}")
    pairs = _pair_records(source_root, evidence, resolutions)
    known_pairs = {record.pair_id for record in pairs}
    if set(resolutions) - known_pairs:
        raise SourceSelectionError(
            f"Reviewed pair IDs are absent from source: {sorted(set(resolutions) - known_pairs)}"
        )
    selected: set[str] = set()
    excluded: dict[str, ExcludedSelectionFile] = {}
    paired_paths: set[str] = set()
    group_mapping: dict[str, str] = {}
    for record in pairs:
        paired_paths.update(record.before_relative_paths)
        paired_paths.update(record.after_relative_paths)
        for path in record.before_relative_paths:
            excluded[path] = ExcludedSelectionFile(
                relative_path=path, reason="LEGACY_BEFORE_INPUT", pair_id=record.pair_id
            )
        if record.status == "VALID_PAIR":
            selected.update(record.after_relative_paths)
        elif record.reviewed_resolution == "ACCEPT_AFTER_AS_COLOR_TARGET":
            for path in record.after_relative_paths:
                item = by_path[path]
                if item.chroma is None or item.chroma.exact_grayscale:
                    raise SourceSelectionError(
                        f"Reviewed pair acceptance is not a color target: {path}"
                    )
                selected.add(path)
        else:
            reason: SelectionReason = (
                "AMBIGUOUS_PAIR_IDENTITY"
                if record.status == "AMBIGUOUS_PAIR"
                else (
                    "ORPHAN_ROLE_FILE"
                    if record.status in {"ORPHAN_BEFORE", "ORPHAN_AFTER"}
                    else "INVALID_PAIRED_AFTER"
                )
            )
            for path in record.after_relative_paths:
                excluded[path] = ExcludedSelectionFile(
                    relative_path=path, reason=reason, pair_id=record.pair_id
                )
    for item in evidence:
        path = item.relative_path
        if not item.supported_image:
            continue
        if not item.decoded:
            excluded[path] = ExcludedSelectionFile(
                relative_path=path, reason="CORRUPT_OR_UNREADABLE"
            )
        elif path not in paired_paths:
            if item.chroma is not None and not item.chroma.exact_grayscale:
                selected.add(path)
            else:
                excluded[path] = ExcludedSelectionFile(
                    relative_path=path, reason="EXACT_GRAYSCALE_TARGET"
                )
    for path in include:
        item = by_path[path]
        if not item.decoded:
            raise SourceSelectionError(f"Reviewed include is not decodable: {path}")
        selected.add(path)
        excluded.pop(path, None)
    for path in exclude:
        selected.discard(path)
        excluded[path] = ExcludedSelectionFile(relative_path=path, reason="REVIEWED_EXCLUSION")
    selected_paths = sorted(selected)
    if not selected_paths:
        raise SourceSelectionError("Selection contains no authoritative targets.")
    normalized_stems: dict[str, list[str]] = defaultdict(list)
    for path in selected_paths:
        stem = PurePosixPath(path).stem.casefold()
        stem = re.sub(r"(?:[_-])(before|after)$", "", stem, flags=re.IGNORECASE)
        normalized = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
        if normalized:
            normalized_stems[normalized].append(path)
    for identity, paths in sorted(normalized_stems.items()):
        if len(paths) > 1:
            group_id = f"normalized-stem-{sha256_bytes(identity.encode())[:24]}"
            for path in paths:
                group_mapping[path] = group_id
    for path, group_id in reviewed_groups.items():
        if path not in selected:
            raise SourceSelectionError(f"Reviewed group mapping path is not selected: {path}")
        group_mapping[path] = group_id
    selected_evidence = [by_path[path] for path in selected_paths]
    classifications = Counter(
        item.chroma.classification for item in selected_evidence if item.chroma is not None
    )
    selected_set_hash = sha256_bytes(
        canonical_json_bytes(
            [
                {
                    "relative_path": path,
                    "source_sha256": by_path[path].source_sha256,
                    "group_id": group_mapping.get(path),
                }
                for path in selected_paths
            ]
        )
    )
    reviewed_grayscale_count = 0
    for path in selected_paths:
        chroma = by_path[path].chroma
        if chroma is not None and chroma.exact_grayscale and path in include:
            reviewed_grayscale_count += 1
    return SourceSelectionManifest(
        original_source_root_identity=_source_root_identity(evidence),
        file_evidence=evidence,
        pair_records=pairs,
        pair_audit_summary=_summary(pairs),
        selected_normalized_paths=selected_paths,
        excluded_files=sorted(excluded.values(), key=lambda item: item.relative_path),
        selected_to_group_mapping=dict(sorted(group_mapping.items())),
        reviewed_include_paths=include,
        reviewed_exclude_paths=exclude,
        reviewed_pair_resolutions=resolutions,
        reviewed_group_mapping=reviewed_groups,
        selected_file_count=len(selected_paths),
        excluded_file_count=len(excluded),
        exact_grayscale_selected_count=classifications["EXACT_GRAYSCALE_TARGET"],
        reviewed_exact_grayscale_selected_count=reviewed_grayscale_count,
        low_chroma_selected_count=classifications["LOW_CHROMA_TARGET"],
        color_target_selected_count=classifications["COLOR_TARGET"],
        selected_set_hash=selected_set_hash,
    )


def write_source_selection(path: Path, manifest: SourceSelectionManifest) -> None:
    write_canonical_json(path, manifest)


def load_source_selection(path: Path) -> tuple[SourceSelectionManifest, str]:
    try:
        raw_bytes = path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
        manifest = SourceSelectionManifest.model_validate(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise SourceSelectionError(f"Invalid source selection manifest '{path}': {exc}") from exc
    if raw_bytes != canonical_json_bytes(manifest):
        raise SourceSelectionError(f"Selection manifest is not canonical JSON: {path}")
    return manifest, sha256_bytes(raw_bytes)


def validate_source_selection(
    source_root: Path, manifest: SourceSelectionManifest
) -> SourceSelectionManifest:
    """Recompute the complete manifest to reject drift or coordinated tampering."""

    recomputed = create_source_selection(
        source_root,
        reviewed_include_paths=manifest.reviewed_include_paths,
        reviewed_exclude_paths=manifest.reviewed_exclude_paths,
        reviewed_pair_resolutions=manifest.reviewed_pair_resolutions,
        reviewed_group_mapping=manifest.reviewed_group_mapping,
    )
    if recomputed != manifest:
        raise SourceSelectionError(
            "Source selection manifest disagrees with the complete original source tree."
        )
    return recomputed


__all__ = [
    "SourceSelectionError",
    "chroma_suitability",
    "create_source_selection",
    "load_source_selection",
    "validate_source_selection",
    "write_source_selection",
]
