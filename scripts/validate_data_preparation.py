"""Run a generated-only deterministic preparation and tamper-detection smoke."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from image_colorizer.data_preparation.algorithms import (  # noqa: E402
    duplicate_evidence,
    duplicate_records,
    near_duplicate_records,
    split_counts,
)
from image_colorizer.data_preparation.canonical import (  # noqa: E402
    canonical_split_hash,
    write_canonical_json,
)
from image_colorizer.data_preparation.schemas import (  # noqa: E402
    DuplicateEvidence,
    RootManifest,
    SplitCounts,
    SplitManifest,
    SplitName,
)

SPLITS: tuple[SplitName, ...] = ("train", "validation", "test")


def _run(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        check=False,
        text=True,
    )


def _source_hashes(source: Path) -> dict[str, str]:
    return {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source.rglob("*.png"))
    }


def _generate_sources(source: Path) -> dict[str, str]:
    groups: dict[str, str] = {}
    for index in range(12):
        directory = source / ("nested" if index % 2 else "")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"sample_{index:02d}.png"
        image = Image.new("RGB", (12, 10))
        pixels = image.load()
        assert pixels is not None
        for y in range(image.height):
            for x in range(image.width):
                pixels[x, y] = (
                    (index * 31 + x * 17 + y * 5) % 256,
                    (index * 47 + x * 7 + y * 23) % 256,
                    (index * 61 + x * 13 + y * 11) % 256,
                )
        image.save(path, format="PNG", compress_level=6)
        if index < 4:
            groups[path.relative_to(source).as_posix()] = f"subject-{index // 2}"
    left_color, right_color = _find_grayscale_collision()
    for name, color, compression in (
        ("grayscale-collision-left.png", left_color, 1),
        ("grayscale-collision-right.png", right_color, 6),
    ):
        Image.new("RGB", (12, 10), color).save(
            source / name,
            format="PNG",
            compress_level=compression,
        )
    return groups


def _find_grayscale_collision() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    by_grayscale: dict[int, tuple[int, int, int]] = {}
    for red in range(0, 256, 17):
        for green in range(0, 256, 17):
            for blue in range(0, 256, 17):
                color = (red, green, blue)
                grayscale = cast(
                    int,
                    Image.new("RGB", (1, 1), color).convert("L").getpixel((0, 0)),
                )
                previous = by_grayscale.setdefault(grayscale, color)
                if previous != color:
                    return previous, color
    raise RuntimeError("Deterministic Pillow grayscale collision search failed.")


def _manifest_bytes(prepared: Path) -> dict[str, bytes]:
    return {
        path.relative_to(prepared).as_posix(): path.read_bytes()
        for path in sorted(prepared.rglob("*.json"))
    }


def _read_root(prepared: Path) -> RootManifest:
    return RootManifest.model_validate_json(
        (prepared / "manifest.json").read_text(encoding="utf-8")
    )


def _read_splits(prepared: Path) -> dict[SplitName, SplitManifest]:
    return {
        split: SplitManifest.model_validate_json(
            (prepared / "manifests" / f"{split}.json").read_text(encoding="utf-8")
        )
        for split in SPLITS
    }


def _coordinate_invalid_reassignment(prepared: Path) -> None:
    root = _read_root(prepared)
    manifests = _read_splits(prepared)
    source_split = next(split for split, value in manifests.items() if value.entries)
    split_order: tuple[SplitName, ...] = ("test", "validation", "train")
    destination_split: SplitName = next(split for split in split_order if split != source_split)
    grayscale_counts: dict[str, int] = {}
    for manifest in manifests.values():
        for candidate in manifest.entries:
            grayscale_counts[candidate.prepared_grayscale_sha256] = (
                grayscale_counts.get(candidate.prepared_grayscale_sha256, 0) + 1
            )
    entry_index = next(
        index
        for index, candidate in enumerate(manifests[source_split].entries)
        if grayscale_counts[candidate.prepared_grayscale_sha256] == 1
    )
    entry = manifests[source_split].entries.pop(entry_index)
    for attribute, suffix in (
        ("rgb_output_path", "_after.png"),
        ("grayscale_output_path", "_before.png"),
    ):
        old_path = prepared / getattr(entry, attribute)
        new_relative = f"{destination_split}/{entry.source_id}{suffix}"
        new_path = prepared / new_relative
        new_path.parent.mkdir(exist_ok=True)
        old_path.rename(new_path)
        setattr(entry, attribute, new_relative)
    entry.split = destination_split
    manifests[destination_split].entries.append(entry)

    entries = [item for split in SPLITS for item in manifests[split].entries]
    counts = split_counts(entries)
    root.actual_counts = SplitCounts(
        train=counts["train"],
        validation=counts["validation"],
        test=counts["test"],
    )
    root.duplicate_evidence = duplicate_evidence(entries)
    root.near_duplicates.pairs = near_duplicate_records(
        entries,
        root.near_duplicates.threshold,
    )
    root.canonical_split_hash = canonical_split_hash(root, entries)
    for split, manifest in manifests.items():
        manifest.entries.sort(key=lambda item: item.source_id)
        write_canonical_json(
            prepared / "manifests" / f"{split}.json",
            manifest,
        )
    write_canonical_json(prepared / "manifest.json", root)


def _coordinate_grayscale_leakage(prepared: Path) -> str:
    root = _read_root(prepared)
    manifests = _read_splits(prepared)
    entries = [item for split in SPLITS for item in manifests[split].entries]
    by_grayscale: dict[str, list] = {}
    for entry in entries:
        by_grayscale.setdefault(entry.prepared_grayscale_sha256, []).append(entry)
    grayscale_hash, collision = next(
        (content_hash, members)
        for content_hash, members in by_grayscale.items()
        if len(members) >= 2
    )
    entry = collision[0]
    source_split = entry.split
    split_order: tuple[SplitName, ...] = ("test", "validation", "train")
    destination_split: SplitName = next(split for split in split_order if split != source_split)
    manifests[source_split].entries.remove(entry)
    for attribute, suffix in (
        ("rgb_output_path", "_after.png"),
        ("grayscale_output_path", "_before.png"),
    ):
        old_path = prepared / getattr(entry, attribute)
        new_relative = f"{destination_split}/{entry.source_id}{suffix}"
        new_path = prepared / new_relative
        new_path.parent.mkdir(exist_ok=True)
        old_path.rename(new_path)
        setattr(entry, attribute, new_relative)
    entry.split = destination_split
    manifests[destination_split].entries.append(entry)

    entries = [item for split in SPLITS for item in manifests[split].entries]
    counts = split_counts(entries)
    root.actual_counts = SplitCounts(
        train=counts["train"],
        validation=counts["validation"],
        test=counts["test"],
    )
    root.duplicate_evidence = DuplicateEvidence(
        source_bytes=duplicate_records(entries, "source_bytes"),
        prepared_rgb=duplicate_records(entries, "prepared_rgb"),
        prepared_grayscale=[],
    )
    root.near_duplicates.pairs = near_duplicate_records(
        entries,
        root.near_duplicates.threshold,
    )
    root.canonical_split_hash = canonical_split_hash(root, entries)
    for split, manifest in manifests.items():
        manifest.entries.sort(key=lambda item: item.source_id)
        write_canonical_json(
            prepared / "manifests" / f"{split}.json",
            manifest,
        )
    write_canonical_json(prepared / "manifest.json", root)
    return grayscale_hash


def _same_pixel_reencode(path: Path) -> None:
    with Image.open(path) as image:
        image.convert("RGB").save(path, format="PNG", compress_level=0)


def _require_success(result: subprocess.CompletedProcess[str], label: str) -> dict:
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed with exit {result.returncode}: {result.stderr.strip()}")
    return dict(json.loads(result.stdout))


def main() -> None:
    """Prove deterministic manifests, independent validation, and tamper rejection."""

    repository_root = REPOSITORY_ROOT
    with tempfile.TemporaryDirectory(prefix="image-colorizer-data-smoke-") as temp_name:
        root = Path(temp_name)
        source = root / "source"
        first = root / "prepared-first"
        second = root / "prepared-second"
        prepared_tampered = root / "prepared-file-tampered"
        assignment_tampered = root / "assignment-tampered"
        grayscale_tampered = root / "grayscale-tampered"
        source_tampered = root / "source-byte-tampered"
        conflicting_groups_output = root / "conflicting-groups-output"
        caller_destination = root / "caller-destination"
        metadata_path = root / "metadata.json"
        conflicting_metadata_path = root / "conflicting-metadata.json"
        groups = _generate_sources(source)
        metadata_path.write_text(
            json.dumps(
                {
                    "source_name": "generated-smoke-collection",
                    "source_version": "1",
                    "source_reference": "local-generated-smoke",
                    "license": "CC-BY-4.0",
                    "license_reference": None,
                    "retrieval_date": "2026-07-27",
                    "preprocessing_version": "prepared-rgb-v1",
                    "notes": "Temporary generated evidence only.",
                    "source_to_group_mapping": groups,
                }
            ),
            encoding="utf-8",
        )
        source_before = _source_hashes(source)
        conflicting_groups = {
            **groups,
            "grayscale-collision-left.png": "grayscale-group-a",
            "grayscale-collision-right.png": "grayscale-group-b",
        }
        conflicting_metadata_path.write_text(
            json.dumps(
                {
                    "source_name": "generated-smoke-collection",
                    "source_version": "1",
                    "source_reference": "local-generated-smoke",
                    "license": "CC-BY-4.0",
                    "license_reference": None,
                    "retrieval_date": "2026-07-27",
                    "preprocessing_version": "prepared-rgb-v1",
                    "notes": "Temporary generated conflict evidence only.",
                    "source_to_group_mapping": conflicting_groups,
                }
            ),
            encoding="utf-8",
        )

        summaries: list[dict] = []
        for destination in (first, second):
            result = _run(
                [
                    sys.executable,
                    "-m",
                    "image_colorizer.cli",
                    "prepare",
                    "--source",
                    str(source),
                    "--metadata",
                    str(metadata_path),
                    "--output",
                    str(destination),
                    "--seed",
                    "2026",
                    "--train-ratio",
                    "0.6",
                    "--val-ratio",
                    "0.2",
                    "--test-ratio",
                    "0.2",
                    "--near-duplicate-threshold",
                    "4",
                ],
                cwd=repository_root,
            )
            summaries.append(_require_success(result, f"prepare {destination.name}"))

        manifests_identical = _manifest_bytes(first) == _manifest_bytes(second)
        hashes_identical = (
            summaries[0]["canonical_split_hash"] == summaries[1]["canonical_split_hash"]
        )
        if not manifests_identical or not hashes_identical:
            raise RuntimeError("Repeated preparation did not produce identical evidence.")

        manifest = _read_root(first)
        grayscale_records = manifest.duplicate_evidence.prepared_grayscale
        if len(grayscale_records) != 1:
            raise RuntimeError("Expected one exact prepared-grayscale duplicate record.")
        collision_ids = set(grayscale_records[0].source_ids)
        collision_entries = [
            entry
            for manifest_value in _read_splits(first).values()
            for entry in manifest_value.entries
            if entry.source_id in collision_ids
        ]
        if (
            len(collision_entries) != 2
            or collision_entries[0].source_sha256 == collision_entries[1].source_sha256
            or collision_entries[0].prepared_rgb_sha256 == collision_entries[1].prepared_rgb_sha256
            or collision_entries[0].prepared_grayscale_sha256
            != collision_entries[1].prepared_grayscale_sha256
            or collision_entries[0].split != collision_entries[1].split
        ):
            raise RuntimeError("Generated RGB sources did not prove grayscale containment.")

        source_validation_results = []
        prepared_only_results = []
        for destination in (first, second):
            source_result = _run(
                [
                    sys.executable,
                    "-m",
                    "image_colorizer.cli",
                    "validate-data",
                    "--prepared",
                    str(destination),
                    "--source",
                    str(source),
                ],
                cwd=repository_root,
            )
            source_validation_results.append(
                _require_success(source_result, f"source-validate {destination.name}")
            )
            prepared_result = _run(
                [
                    sys.executable,
                    "-m",
                    "image_colorizer.cli",
                    "validate-data",
                    "--prepared",
                    str(destination),
                ],
                cwd=repository_root,
            )
            prepared_only_results.append(
                _require_success(prepared_result, f"prepared-validate {destination.name}")
            )
        if not all(result["source_verified"] is True for result in source_validation_results):
            raise RuntimeError("Source-bound validation did not report full source assurance.")
        if not all(result["source_verified"] is False for result in prepared_only_results):
            raise RuntimeError("Prepared-only validation did not report its limited scope.")

        shutil.copytree(source, source_tampered)
        _same_pixel_reencode(sorted(source_tampered.rglob("*.png"))[0])
        source_tamper_result = _run(
            [
                sys.executable,
                "-m",
                "image_colorizer.cli",
                "validate-data",
                "--prepared",
                str(first),
                "--source",
                str(source_tampered),
            ],
            cwd=repository_root,
        )
        if source_tamper_result.returncode == 0:
            raise RuntimeError("Same-pixel source-byte tampering unexpectedly passed.")

        shutil.copytree(first, assignment_tampered)
        _coordinate_invalid_reassignment(assignment_tampered)
        assignment_tamper_result = _run(
            [
                sys.executable,
                "-m",
                "image_colorizer.cli",
                "validate-data",
                "--prepared",
                str(assignment_tampered),
            ],
            cwd=repository_root,
        )
        if assignment_tamper_result.returncode == 0:
            raise RuntimeError("Coordinated split reassignment unexpectedly passed.")

        shutil.copytree(first, grayscale_tampered)
        grayscale_hash = _coordinate_grayscale_leakage(grayscale_tampered)
        grayscale_tamper_result = _run(
            [
                sys.executable,
                "-m",
                "image_colorizer.cli",
                "validate-data",
                "--prepared",
                str(grayscale_tampered),
            ],
            cwd=repository_root,
        )
        if (
            grayscale_tamper_result.returncode == 0
            or grayscale_hash not in grayscale_tamper_result.stderr
        ):
            raise RuntimeError("Coordinated grayscale leakage tampering unexpectedly passed.")

        shutil.copytree(first, prepared_tampered)
        tamper_target = sorted(prepared_tampered.rglob("*_after.png"))[0]
        tamper_target.write_bytes(b"intentional tamper")
        tamper_result = _run(
            [
                sys.executable,
                "-m",
                "image_colorizer.cli",
                "validate-data",
                "--prepared",
                str(prepared_tampered),
            ],
            cwd=repository_root,
        )
        if tamper_result.returncode == 0:
            raise RuntimeError("Tampered prepared file unexpectedly passed validation.")

        source_unchanged = source_before == _source_hashes(source)
        if not source_unchanged:
            raise RuntimeError("Preparation mutated the generated source collection.")

        if manifest.near_duplicates.distance_evaluations > (
            manifest.near_duplicates.distance_evaluation_limit
        ):
            raise RuntimeError("Near-duplicate work exceeded its recorded bound.")

        conflict_result = _run(
            [
                sys.executable,
                "-m",
                "image_colorizer.cli",
                "prepare",
                "--source",
                str(source),
                "--metadata",
                str(conflicting_metadata_path),
                "--output",
                str(conflicting_groups_output),
            ],
            cwd=repository_root,
        )
        if (
            conflict_result.returncode == 0
            or conflicting_groups_output.exists()
            or "prepared grayscale hash" not in conflict_result.stderr
        ):
            raise RuntimeError("Conflicting grayscale groups were not safely rejected.")

        caller_destination.mkdir()
        publication_result = _run(
            [
                sys.executable,
                "-m",
                "image_colorizer.cli",
                "prepare",
                "--source",
                str(source),
                "--metadata",
                str(metadata_path),
                "--output",
                str(caller_destination),
            ],
            cwd=repository_root,
        )
        if publication_result.returncode == 0 or not caller_destination.is_dir():
            raise RuntimeError("Existing caller destination was not preserved.")

        print(
            json.dumps(
                {
                    "canonical_manifests_identical": manifests_identical,
                    "canonical_split_hash": summaries[0]["canonical_split_hash"],
                    "conflicting_grayscale_groups_rejected": (conflict_result.returncode != 0),
                    "grayscale_collision_prepared_rgb_distinct": (
                        collision_entries[0].prepared_rgb_sha256
                        != collision_entries[1].prepared_rgb_sha256
                    ),
                    "grayscale_collision_source_bytes_distinct": (
                        collision_entries[0].source_sha256 != collision_entries[1].source_sha256
                    ),
                    "grayscale_collision_split": collision_entries[0].split,
                    "grayscale_collision_sha256": grayscale_hash,
                    "grayscale_tamper_validation_exit_code": (grayscale_tamper_result.returncode),
                    "manifest_schema_version": manifest.schema_version,
                    "preparation_algorithm_version": (manifest.preparation_algorithm_version),
                    "assignment_tamper_validation_exit_code": (assignment_tamper_result.returncode),
                    "caller_destination_preserved": caller_destination.is_dir(),
                    "near_duplicate_index_node_count": (manifest.near_duplicates.index_node_count),
                    "near_duplicate_distance_evaluations": (
                        manifest.near_duplicates.distance_evaluations
                    ),
                    "near_duplicate_distance_evaluation_limit": (
                        manifest.near_duplicates.distance_evaluation_limit
                    ),
                    "prepared_only_source_verified": [
                        result["source_verified"] for result in prepared_only_results
                    ],
                    "source_bound_validations": [
                        result["source_verified"] for result in source_validation_results
                    ],
                    "source_count": summaries[0]["source_count"],
                    "source_hashes_unchanged": source_unchanged,
                    "source_tamper_validation_exit_code": (source_tamper_result.returncode),
                    "tamper_validation_exit_code": tamper_result.returncode,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
