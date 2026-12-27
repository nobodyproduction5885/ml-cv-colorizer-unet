"""Inspect a private local image collection without modifying source files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import image_colorizer as _image_colorizer  # noqa: E402,F401
from dataset import SUPPORTED_IMAGE_SUFFIXES  # noqa: E402
from image_colorizer.data_preparation.algorithms import image_dhash  # noqa: E402
from image_colorizer.data_preparation.near_duplicate_index import (  # noqa: E402
    exact_dhash_bktree_search,
)
from image_colorizer.data_preparation.schemas import ManifestEntry  # noqa: E402
from image_colorizer.data_preparation.source_selection import (  # noqa: E402
    create_source_selection,
    write_source_selection,
)

INVENTORY_SCHEMA_VERSION = 2
INVENTORY_ALGORITHM_VERSION = "local-pilot-inventory-v2"
TINY_EDGE = 64
LARGE_EDGE = 12_000
LARGE_PIXELS = 100_000_000


@dataclass(frozen=True)
class _Decoded:
    relative_path: str
    item_id: str
    source_sha256: str
    rgb_sha256: str
    grayscale_sha256: str
    fingerprint: str
    image_format: str
    source_mode: str
    width: int
    height: int
    aspect_ratio: float
    alpha: bool
    frames: int
    grayscale_only: bool
    nearly_monochrome: bool


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def components(self) -> list[list[str]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            grouped[self.find(item)].append(item)
        return sorted(
            (sorted(group) for group in grouped.values() if len(group) > 1),
            key=lambda group: (group[0], len(group)),
        )


def _hash_pixels(image: Image.Image) -> str:
    digest = hashlib.sha256()
    digest.update(image.mode.encode("ascii"))
    digest.update(b"\0")
    digest.update(str(image.width).encode("ascii"))
    digest.update(b"x")
    digest.update(str(image.height).encode("ascii"))
    digest.update(b"\0")
    digest.update(image.tobytes())
    return digest.hexdigest()


def _percentile(values: list[int], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _dimension_summary(values: list[int]) -> dict[str, float | int]:
    return {
        "minimum": min(values),
        "p05": _percentile(values, 0.05),
        "p25": _percentile(values, 0.25),
        "median": statistics.median(values),
        "p75": _percentile(values, 0.75),
        "p95": _percentile(values, 0.95),
        "maximum": max(values),
    }


def _duplicate_groups(records: list[_Decoded], attribute: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[_Decoded]] = defaultdict(list)
    for record in records:
        grouped[str(getattr(record, attribute))].append(record)
    return [
        {
            "digest": digest,
            "count": len(members),
            "item_ids": sorted(member.item_id for member in members),
            "relative_paths": sorted(member.relative_path for member in members),
        }
        for digest, members in sorted(grouped.items())
        if len(members) > 1
    ]


def _collision_groups(paths: list[str], key: Any) -> list[dict[str, Any]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        grouped[str(key(path))].append(path)
    return [
        {"key": collision_key, "relative_paths": sorted(members)}
        for collision_key, members in sorted(grouped.items())
        if len(members) > 1
    ]


def _manifest_entry(record: _Decoded, index: int) -> ManifestEntry:
    return ManifestEntry(
        source_id=record.item_id,
        group_id=None,
        source_relative_path=record.relative_path,
        source_sha256=record.source_sha256,
        prepared_rgb_sha256=record.rgb_sha256,
        prepared_grayscale_sha256=record.grayscale_sha256,
        width=record.width,
        height=record.height,
        split="train",
        rgb_output_path=f"train/item-{index:08d}_after.png",
        grayscale_output_path=f"train/item-{index:08d}_before.png",
        image_fingerprint=record.fingerprint,
    )


def _grouping_report(
    records: list[_Decoded],
    duplicate_sets: dict[str, list[dict[str, Any]]],
    near_pairs: list[Any],
) -> dict[str, Any]:
    ids = [record.item_id for record in records]
    strict = _UnionFind(ids)
    by_id = {record.item_id: record for record in records}
    for exact_groups in duplicate_sets.values():
        for exact_group in exact_groups:
            member_ids = exact_group["item_ids"]
            for member in member_ids[1:]:
                strict.union(member_ids[0], member)

    assisted = _UnionFind(ids)
    for group in strict.components():
        for member in group[1:]:
            assisted.union(group[0], member)

    stem_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    sequence_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in records:
        path = Path(record.relative_path)
        parent = path.parent.as_posix().casefold()
        stem = unicodedata.normalize("NFKC", path.stem).casefold()
        normalized_stem = re.sub(r"[\W_]+", "-", stem).strip("-")
        stem_groups[(parent, normalized_stem)].append(record.item_id)
        sequence_key = re.sub(r"(?:[-_ ]?(?:copy|edit|final|v)?\d+)+$", "", stem)
        sequence_key = re.sub(r"[\W_]+", "-", sequence_key).strip("-")
        if sequence_key and sequence_key != normalized_stem:
            sequence_groups[(parent, sequence_key)].append(record.item_id)

    suggestions: list[dict[str, Any]] = []
    for evidence, suggestion_groups in (
        ("normalized_stem", stem_groups),
        ("numbered_sequence", sequence_groups),
    ):
        for (parent, key), members in sorted(suggestion_groups.items()):
            unique = sorted(set(members))
            if len(unique) < 2:
                continue
            suggestions.append(
                {
                    "evidence": evidence,
                    "parent_directory": parent,
                    "normalized_key": key,
                    "item_ids": unique,
                    "relative_paths": sorted(by_id[item].relative_path for item in unique),
                }
            )
            for member in unique[1:]:
                assisted.union(unique[0], member)

    advisory_edges = [
        {
            "left_item_id": pair.left_source_id,
            "right_item_id": pair.right_source_id,
            "hamming_distance": pair.hamming_distance,
            "left_relative_path": by_id[pair.left_source_id].relative_path,
            "right_relative_path": by_id[pair.right_source_id].relative_path,
        }
        for pair in near_pairs
    ]
    return {
        "default_mode": "strict",
        "strict": {
            "policy": "mandatory exact source/RGB/grayscale content connectivity only",
            "connected_groups": strict.components(),
        },
        "assisted": {
            "policy": "strict groups plus conservative filename and sequence suggestions",
            "suggested_groups": suggestions,
            "connected_groups": assisted.components(),
        },
        "advisory_near_duplicate_edges": advisory_edges,
        "near_duplicates_are_not_automatically_identity_groups": True,
        "semantic_person_identity_inference": False,
    }


def inspect_dataset(source: Path, *, near_duplicate_threshold: int = 4) -> dict[str, Any]:
    """Return a complete machine-readable local inventory."""

    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    all_files = sorted(path for path in source.rglob("*") if path.is_file())
    supported = [path for path in all_files if path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES]
    unsupported = [
        path.relative_to(source).as_posix()
        for path in all_files
        if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES
    ]

    decoded: list[_Decoded] = []
    corrupt: list[dict[str, str]] = []
    for path in supported:
        relative = path.relative_to(source).as_posix()
        try:
            source_bytes = path.read_bytes()
            source_hash = hashlib.sha256(source_bytes).hexdigest()
            with Image.open(path) as opened:
                image_format = opened.format or "UNKNOWN"
                source_mode = opened.mode
                frames = int(getattr(opened, "n_frames", 1))
                alpha = "A" in opened.getbands() or "transparency" in opened.info
                opened.seek(0)
                opened.load()
                rgb = opened.convert("RGB")
            grayscale = rgb.convert("L")
            red, green, blue = rgb.split()
            grayscale_only = (
                ImageChops.difference(red, green).getbbox() is None
                and ImageChops.difference(red, blue).getbbox() is None
            )
            sample = rgb.copy()
            sample.thumbnail((256, 256), Image.Resampling.BILINEAR)
            nearly_monochrome = max(ImageStat.Stat(sample).stddev) < 5.0
            decoded.append(
                _Decoded(
                    relative_path=relative,
                    item_id=hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16],
                    source_sha256=source_hash,
                    rgb_sha256=_hash_pixels(rgb),
                    grayscale_sha256=_hash_pixels(grayscale),
                    fingerprint=image_dhash(rgb),
                    image_format=image_format,
                    source_mode=source_mode,
                    width=rgb.width,
                    height=rgb.height,
                    aspect_ratio=rgb.width / rgb.height,
                    alpha=alpha,
                    frames=frames,
                    grayscale_only=grayscale_only,
                    nearly_monochrome=nearly_monochrome,
                )
            )
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            corrupt.append(
                {
                    "relative_path": relative,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    if not decoded:
        raise ValueError("No decodable supported images were found.")
    duplicate_sets = {
        "source_bytes": _duplicate_groups(decoded, "source_sha256"),
        "decoded_rgb": _duplicate_groups(decoded, "rgb_sha256"),
        "prepared_grayscale": _duplicate_groups(decoded, "grayscale_sha256"),
    }
    entries = [_manifest_entry(record, index) for index, record in enumerate(decoded)]
    near = exact_dhash_bktree_search(entries, near_duplicate_threshold)
    paths = [record.relative_path for record in decoded]
    widths = [record.width for record in decoded]
    heights = [record.height for record in decoded]
    parent_counts = Counter(Path(path).parent.as_posix() for path in paths)

    suspicious_tiny = [
        record.relative_path for record in decoded if min(record.width, record.height) < TINY_EDGE
    ]
    unusually_large = [
        record.relative_path
        for record in decoded
        if max(record.width, record.height) > LARGE_EDGE
        or record.width * record.height > LARGE_PIXELS
    ]
    filename_flags = [
        record.relative_path
        for record in decoded
        if re.search(r"(?:watermark|sample|preview)", record.relative_path, re.IGNORECASE)
    ]
    context_ui_flags = [
        record.relative_path
        for record in decoded
        if re.search(r"(?:screenshot|screen[-_ ]?shot|ui[-_ ]?asset)", record.relative_path, re.I)
    ]
    selection = create_source_selection(source)
    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "algorithm_version": INVENTORY_ALGORITHM_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_reference": "operator-selected local collection (absolute path omitted)",
        "counts": {
            "total_files_discovered": len(all_files),
            "supported_image_files": len(supported),
            "accepted_images": len(decoded),
            "unsupported_files": len(unsupported),
            "corrupt_or_unreadable_images": len(corrupt),
        },
        "unsupported": {"count": len(unsupported), "relative_paths": unsupported},
        "corrupt_or_unreadable": corrupt,
        "formats": dict(sorted(Counter(record.image_format for record in decoded).items())),
        "source_modes": dict(sorted(Counter(record.source_mode for record in decoded).items())),
        "decoded_rgb_modes": {"RGB": len(decoded)},
        "dimensions": {
            "width": _dimension_summary(widths),
            "height": _dimension_summary(heights),
            "short_edge": _dimension_summary(
                [min(record.width, record.height) for record in decoded]
            ),
            "long_edge": _dimension_summary(
                [max(record.width, record.height) for record in decoded]
            ),
            "aspect_ratio": {
                "minimum": min(record.aspect_ratio for record in decoded),
                "median": statistics.median(record.aspect_ratio for record in decoded),
                "maximum": max(record.aspect_ratio for record in decoded),
            },
        },
        "orientation": {
            "portrait": sum(record.height > record.width for record in decoded),
            "landscape": sum(record.width > record.height for record in decoded),
            "square": sum(record.width == record.height for record in decoded),
        },
        "alpha_channel_count": sum(record.alpha for record in decoded),
        "animation_or_multiframe_count": sum(record.frames > 1 for record in decoded),
        "grayscale_only_source_count": sum(record.grayscale_only for record in decoded),
        "nearly_monochrome_source_count": sum(record.nearly_monochrome for record in decoded),
        "pair_audit": {
            **selection.pair_audit_summary.model_dump(mode="json"),
            "status_counts": dict(
                sorted(Counter(record.status for record in selection.pair_records).items())
            ),
        },
        "chroma_suitability": {
            "policy_version": selection.chroma_suitability_version,
            "selected_draft_counts": {
                "color_target": selection.color_target_selected_count,
                "low_chroma_target": selection.low_chroma_selected_count,
                "exact_grayscale_target": selection.exact_grayscale_selected_count,
            },
        },
        "suspiciously_tiny": {
            "threshold_short_edge_lt": TINY_EDGE,
            "count": len(suspicious_tiny),
            "relative_paths": suspicious_tiny,
        },
        "unusually_large": {
            "threshold_long_edge_gt": LARGE_EDGE,
            "threshold_pixels_gt": LARGE_PIXELS,
            "count": len(unusually_large),
            "relative_paths": unusually_large,
        },
        "duplicates": duplicate_sets,
        "near_duplicates": {
            "algorithm": "pillow-dhash-9x8-l-v1",
            "strategy": "exact-dhash-bktree-v1",
            "threshold": near_duplicate_threshold,
            "source_count": near.source_count,
            "index_node_count": near.index_node_count,
            "distance_evaluations": near.distance_evaluations,
            "pair_count": len(near.pairs),
        },
        "collisions": {
            "basename": _collision_groups(paths, lambda value: Path(value).name),
            "normalized_path": _collision_groups(
                paths, lambda value: unicodedata.normalize("NFC", value.replace("\\", "/"))
            ),
            "case_fold": _collision_groups(paths, lambda value: value.casefold()),
        },
        "directory_distribution": dict(sorted(parent_counts.items())),
        "simple_quality_flags": {
            "watermark_filename_or_metadata_only": filename_flags,
            "screenshot_or_ui_directory_context_only": context_ui_flags,
        },
        "grouping_suggestions": _grouping_report(decoded, duplicate_sets, near.pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--near-duplicate-threshold", type=int, default=4)
    parser.add_argument("--selection-output", type=Path)
    parser.add_argument(
        "--selection-review",
        type=Path,
        help="Ignored JSON with include_paths, exclude_paths, and pair_resolutions.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to replace existing inventory: {args.output}")
    inventory = inspect_dataset(
        args.source,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.selection_output is not None:
        if args.selection_output.exists():
            raise SystemExit(f"Refusing to replace existing selection: {args.selection_output}")
        review: dict[str, Any] = {}
        if args.selection_review is not None:
            review = json.loads(args.selection_review.read_text(encoding="utf-8"))
        selection = create_source_selection(
            args.source,
            reviewed_include_paths=review.get("include_paths", []),
            reviewed_exclude_paths=review.get("exclude_paths", []),
            reviewed_pair_resolutions=review.get("pair_resolutions", {}),
            reviewed_group_mapping=review.get("group_mapping", {}),
        )
        write_source_selection(args.selection_output, selection)
    print(
        json.dumps(
            {
                "accepted_images": inventory["counts"]["accepted_images"],
                "corrupt_or_unreadable_images": inventory["counts"]["corrupt_or_unreadable_images"],
                "near_duplicate_pair_count": inventory["near_duplicates"]["pair_count"],
                "output": str(args.output),
                "pair_audit": inventory["pair_audit"],
                "selection_output": (
                    str(args.selection_output) if args.selection_output is not None else None
                ),
                "supported_image_files": inventory["counts"]["supported_image_files"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
