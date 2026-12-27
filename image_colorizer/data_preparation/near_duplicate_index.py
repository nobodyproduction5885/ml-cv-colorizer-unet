"""Exact deterministic Hamming-radius indexing for 64-bit image fingerprints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .algorithms import hamming_distance
from .schemas import (
    MAX_NEAR_DUPLICATE_DISTANCE_EVALUATIONS,
    MAX_NEAR_DUPLICATE_SOURCES,
    ManifestEntry,
    NearDuplicateRecord,
    SplitName,
)


class NearDuplicateIndexError(ValueError):
    """Raised when a deterministic indexed search exceeds its declared guard."""


class _FingerprintEntry(Protocol):
    source_id: str
    source_sha256: str
    image_fingerprint: str
    split: SplitName


@dataclass(slots=True)
class _Node:
    fingerprint: str
    entries: list[_FingerprintEntry] = field(default_factory=list)
    children: dict[int, _Node] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NearDuplicateSearchResult:
    """Pairs plus reproducible workload evidence from an exact BK-tree search."""

    pairs: list[NearDuplicateRecord]
    source_count: int
    index_node_count: int
    distance_evaluations: int


class _ExactDHashBKTree:
    def __init__(self, *, distance_evaluation_limit: int) -> None:
        self.root: _Node | None = None
        self.node_count = 0
        self.distance_evaluations = 0
        self.distance_evaluation_limit = distance_evaluation_limit

    def _distance(self, left: str, right: str) -> int:
        if self.distance_evaluations >= self.distance_evaluation_limit:
            raise NearDuplicateIndexError(
                "Near-duplicate indexed search exceeded its exact distance-evaluation "
                f"guard of {self.distance_evaluation_limit}."
            )
        self.distance_evaluations += 1
        return hamming_distance(left, right)

    def query(self, fingerprint: str, threshold: int) -> list[tuple[_FingerprintEntry, int]]:
        if self.root is None:
            return []
        matches: list[tuple[_FingerprintEntry, int]] = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = self._distance(fingerprint, node.fingerprint)
            if distance <= threshold:
                matches.extend((entry, distance) for entry in node.entries)
            lower = distance - threshold
            upper = distance + threshold
            for edge in sorted(node.children, reverse=True):
                if lower <= edge <= upper:
                    pending.append(node.children[edge])
        return matches

    def add(self, entry: _FingerprintEntry) -> None:
        if self.root is None:
            self.root = _Node(entry.image_fingerprint, [entry])
            self.node_count = 1
            return
        node = self.root
        while True:
            distance = self._distance(entry.image_fingerprint, node.fingerprint)
            if distance == 0:
                node.entries.append(entry)
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _Node(entry.image_fingerprint, [entry])
                self.node_count += 1
                return
            node = child


def exact_dhash_bktree_search(
    entries: list[ManifestEntry],
    threshold: int,
    *,
    source_limit: int = MAX_NEAR_DUPLICATE_SOURCES,
    distance_evaluation_limit: int = MAX_NEAR_DUPLICATE_DISTANCE_EVALUATIONS,
) -> NearDuplicateSearchResult:
    """Return every qualifying non-byte-identical pair in stable source-ID order."""

    if threshold < 0 or threshold > 64:
        raise NearDuplicateIndexError("Hamming threshold must be between 0 and 64.")
    if source_limit < 0 or distance_evaluation_limit < 1:
        raise NearDuplicateIndexError("Near-duplicate workload guards must be positive.")
    if len(entries) > source_limit:
        raise NearDuplicateIndexError(
            f"Near-duplicate indexed search received {len(entries)} sources, exceeding "
            f"the declared source guard of {source_limit}."
        )

    ordered = sorted(entries, key=lambda item: item.source_id)
    if len({entry.source_id for entry in ordered}) != len(ordered):
        raise NearDuplicateIndexError("Near-duplicate source IDs must be unique.")

    tree = _ExactDHashBKTree(distance_evaluation_limit=distance_evaluation_limit)
    records: list[NearDuplicateRecord] = []
    for right in ordered:
        for left, distance in tree.query(right.image_fingerprint, threshold):
            if left.source_sha256 == right.source_sha256:
                continue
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
        tree.add(right)

    return NearDuplicateSearchResult(
        pairs=sorted(
            records,
            key=lambda item: (
                item.left_source_id,
                item.right_source_id,
                item.hamming_distance,
            ),
        ),
        source_count=len(ordered),
        index_node_count=tree.node_count,
        distance_evaluations=tree.distance_evaluations,
    )


__all__ = [
    "NearDuplicateIndexError",
    "NearDuplicateSearchResult",
    "exact_dhash_bktree_search",
]
