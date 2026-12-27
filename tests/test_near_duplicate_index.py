from __future__ import annotations

import random

import pytest

from image_colorizer.data_preparation.algorithms import near_duplicate_records
from image_colorizer.data_preparation.near_duplicate_index import (
    NearDuplicateIndexError,
    exact_dhash_bktree_search,
)
from image_colorizer.data_preparation.schemas import ManifestEntry


def _entry(index: int, fingerprint: int, *, source_hash: str | None = None) -> ManifestEntry:
    digest = f"{index + 1:064x}"
    return ManifestEntry(
        source_id=f"source-{index:06d}",
        group_id=None,
        source_relative_path=f"collection/image-{index:06d}.png",
        source_sha256=source_hash or digest,
        prepared_rgb_sha256=f"{index + 100_000:064x}",
        prepared_grayscale_sha256=f"{index + 200_000:064x}",
        width=16,
        height=16,
        split=("train", "validation", "test")[index % 3],
        rgb_output_path=f"train/source-{index:06d}_after.png",
        grayscale_output_path=f"train/source-{index:06d}_before.png",
        image_fingerprint=f"{fingerprint & ((1 << 64) - 1):016x}",
    )


def _assert_matches_exhaustive(entries: list[ManifestEntry], threshold: int) -> None:
    indexed = exact_dhash_bktree_search(entries, threshold)
    assert indexed.pairs == near_duplicate_records(entries, threshold)
    assert indexed.source_count == len(entries)
    assert indexed.index_node_count == len({entry.image_fingerprint for entry in entries})


@pytest.mark.parametrize("count", [0, 1])
def test_empty_and_single_item(count: int) -> None:
    entries = [_entry(0, 0)] if count else []
    result = exact_dhash_bktree_search(entries, 4)
    assert result.pairs == []
    assert result.source_count == count
    assert result.index_node_count == count


def test_duplicate_fingerprints_and_source_byte_exclusion() -> None:
    entries = [_entry(index, 1234) for index in range(4)]
    entries.append(_entry(4, 1234, source_hash=entries[0].source_sha256))
    _assert_matches_exhaustive(entries, 0)
    assert len(exact_dhash_bktree_search(entries, 0).pairs) == 9


def test_maximum_hamming_distance() -> None:
    entries = [_entry(0, 0), _entry(1, (1 << 64) - 1)]
    assert exact_dhash_bktree_search(entries, 63).pairs == []
    result = exact_dhash_bktree_search(entries, 64)
    assert len(result.pairs) == 1
    assert result.pairs[0].hamming_distance == 64


def test_property_indexed_equals_exhaustive_for_generated_collections() -> None:
    for seed in range(24):
        randomizer = random.Random(seed)
        fingerprints = [randomizer.getrandbits(64) for _ in range(randomizer.randrange(2, 70))]
        if seed % 3 == 0:
            fingerprints.extend(fingerprints[:3])
        entries = [_entry(index, value) for index, value in enumerate(fingerprints)]
        for threshold in (0, 1, 2, 4, 8, 16, 64):
            _assert_matches_exhaustive(entries, threshold)


def test_stable_order_and_repeated_deterministic_output() -> None:
    entries = [_entry(index, index * 0x0101010101010101) for index in range(20)]
    first = exact_dhash_bktree_search(list(reversed(entries)), 16)
    second = exact_dhash_bktree_search(entries[::2] + entries[1::2], 16)
    assert first == second
    assert first.pairs == sorted(
        first.pairs,
        key=lambda item: (item.left_source_id, item.right_source_id, item.hamming_distance),
    )


@pytest.mark.parametrize("count", [448, 449, 800])
def test_previous_boundary_and_larger_generated_collection(count: int) -> None:
    randomizer = random.Random(2026 + count)
    entries = [_entry(index, randomizer.getrandbits(64)) for index in range(count)]
    _assert_matches_exhaustive(entries, 2)


def test_workload_guards_reject_deterministically() -> None:
    entries = [_entry(0, 0), _entry(1, 1)]
    with pytest.raises(NearDuplicateIndexError, match="source guard"):
        exact_dhash_bktree_search(entries, 1, source_limit=1)
    with pytest.raises(NearDuplicateIndexError, match="distance-evaluation guard"):
        exact_dhash_bktree_search(entries, 1, distance_evaluation_limit=1)
