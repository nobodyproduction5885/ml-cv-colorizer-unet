"""Stable image-fingerprint and manifest-summary algorithms."""

from __future__ import annotations

from collections import defaultdict

from PIL import Image

from .schemas import (
    MAX_NEAR_DUPLICATE_SOURCES,
    DuplicateContentKind,
    DuplicateEvidence,
    DuplicateRecord,
    ManifestEntry,
    NearDuplicateRecord,
    SplitName,
)


def near_duplicate_comparison_count(source_count: int) -> int:
    """Return the exhaustive unordered-pair workload."""

    if source_count < 0:
        raise ValueError("Source count must be non-negative.")
    return source_count * (source_count - 1) // 2


def validate_near_duplicate_workload(source_count: int) -> int:
    """Validate the indexed-search source guard and return the accepted count."""

    if source_count < 0:
        raise ValueError("Source count must be non-negative.")
    if source_count > MAX_NEAR_DUPLICATE_SOURCES:
        raise ValueError(
            f"Near-duplicate indexed search received {source_count} sources, exceeding "
            f"the declared source guard of {MAX_NEAR_DUPLICATE_SOURCES}."
        )
    return source_count


def image_dhash(image: Image.Image) -> str:
    """Return the documented 64-bit Pillow dHash as lowercase hexadecimal."""

    grayscale = image.convert("L").resize((9, 8), resample=Image.Resampling.BILINEAR)
    pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return f"{value:016x}"


def hamming_distance(left: str, right: str) -> int:
    """Return the bit distance between two fixed-width hexadecimal hashes."""

    return (int(left, 16) ^ int(right, 16)).bit_count()


_DUPLICATE_ATTRIBUTES: dict[DuplicateContentKind, str] = {
    "source_bytes": "source_sha256",
    "prepared_rgb": "prepared_rgb_sha256",
    "prepared_grayscale": "prepared_grayscale_sha256",
}


def duplicate_records(
    entries: list[ManifestEntry],
    content_kind: DuplicateContentKind,
) -> list[DuplicateRecord]:
    """Summarize one exact-content category in stable order."""

    by_hash: dict[str, list[ManifestEntry]] = defaultdict(list)
    attribute = _DUPLICATE_ATTRIBUTES[content_kind]
    for entry in entries:
        by_hash[getattr(entry, attribute)].append(entry)

    records: list[DuplicateRecord] = []
    for content_hash, members in sorted(by_hash.items()):
        if len(members) < 2:
            continue
        splits = {member.split for member in members}
        groups = {member.group_id for member in members if member.group_id is not None}
        if len(splits) != 1:
            raise ValueError(f"Exact {content_kind} SHA-256 {content_hash} crosses splits.")
        if len(groups) > 1:
            raise ValueError(
                f"Exact {content_kind} SHA-256 {content_hash} has conflicting group IDs: "
                f"{sorted(groups)}."
            )
        records.append(
            DuplicateRecord(
                content_sha256=content_hash,
                source_ids=sorted(member.source_id for member in members),
                group_id=next(iter(groups), None),
                split=next(iter(splits)),
                content_kind=content_kind,
            )
        )
    return records


def duplicate_evidence(entries: list[ManifestEntry]) -> DuplicateEvidence:
    """Recompute all exact duplicate categories used for leakage containment."""

    return DuplicateEvidence(
        source_bytes=duplicate_records(entries, "source_bytes"),
        prepared_rgb=duplicate_records(entries, "prepared_rgb"),
        prepared_grayscale=duplicate_records(entries, "prepared_grayscale"),
    )


def near_duplicate_records(
    entries: list[ManifestEntry],
    threshold: int,
) -> list[NearDuplicateRecord]:
    """Build stable review evidence without drawing leakage conclusions."""

    records: list[NearDuplicateRecord] = []
    ordered = sorted(entries, key=lambda item: item.source_id)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if left.source_sha256 == right.source_sha256:
                continue
            distance = hamming_distance(left.image_fingerprint, right.image_fingerprint)
            if distance <= threshold:
                records.append(
                    NearDuplicateRecord(
                        left_source_id=left.source_id,
                        right_source_id=right.source_id,
                        left_fingerprint=left.image_fingerprint,
                        right_fingerprint=right.image_fingerprint,
                        hamming_distance=distance,
                        left_split=left.split,
                        right_split=right.split,
                    )
                )
    return records


def split_counts(entries: list[ManifestEntry]) -> dict[SplitName, int]:
    """Count entries by split."""

    counts: dict[SplitName, int] = {"train": 0, "validation": 0, "test": 0}
    for entry in entries:
        counts[entry.split] += 1
    return counts


__all__ = [
    "duplicate_evidence",
    "duplicate_records",
    "hamming_distance",
    "image_dhash",
    "near_duplicate_comparison_count",
    "near_duplicate_records",
    "split_counts",
    "validate_near_duplicate_workload",
]
