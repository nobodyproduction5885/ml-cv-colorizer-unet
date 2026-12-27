"""Deterministic preparation, independent validation, and tamper evidence."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from PIL import Image
from pydantic import ValidationError
from typer.testing import CliRunner

from image_colorizer.cli import app
from image_colorizer.data_preparation import (
    preparation as preparation_module,
    prepare_dataset,
    validate_prepared_dataset,
)
from image_colorizer.data_preparation.algorithms import (
    duplicate_evidence,
    duplicate_records,
    near_duplicate_comparison_count,
    near_duplicate_records,
    split_counts,
    validate_near_duplicate_workload,
)
from image_colorizer.data_preparation.canonical import (
    canonical_split_hash,
    write_canonical_json,
)
from image_colorizer.data_preparation.preparation import (
    DataPreparationError,
    assign_split_units,
    build_split_units,
    resolve_code_sha,
    validate_unique_normalized_paths,
)
from image_colorizer.data_preparation.schemas import (
    MAX_NEAR_DUPLICATE_SOURCES,
    DuplicateEvidence,
    RootManifest,
    SourceMetadata,
    SplitCounts,
    SplitManifest,
    SplitName,
)
from image_colorizer.data_preparation.validation import DataValidationError

runner = CliRunner()


def _metadata(
    groups: dict[str, str] | None = None,
    **overrides: Any,
) -> SourceMetadata:
    values: dict[str, Any] = {
        "source_name": "synthetic-test-collection",
        "source_version": "1",
        "source_reference": "local-generated-test-fixture",
        "license": "CC-BY-4.0",
        "license_reference": None,
        "retrieval_date": "2026-07-27",
        "preprocessing_version": "prepared-rgb-v1",
        "notes": "Generated only inside pytest temporary directories.",
        "source_to_group_mapping": groups or {},
    }
    values.update(overrides)
    return SourceMetadata.model_validate(values)


def _pattern_image(index: int, *, size: tuple[int, int] = (13, 11)) -> Image.Image:
    image = Image.new("RGB", size)
    pixels = image.load()
    assert pixels is not None
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = (
                (index * 29 + x * 17 + y * 3) % 256,
                (index * 53 + x * 5 + y * 19) % 256,
                (index * 71 + x * 11 + y * 7) % 256,
            )
    return image


def _make_sources(root: Path, count: int = 9) -> list[Path]:
    root.mkdir(parents=True)
    paths: list[Path] = []
    for index in range(count):
        nested = root / ("nested" if index % 2 else "")
        nested.mkdir(exist_ok=True)
        path = nested / f"source_{index:02d}.png"
        _pattern_image(index).save(path, format="PNG", compress_level=6)
        paths.append(path)
    return paths


def _find_grayscale_collision() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Search Pillow output instead of assuming a particular RGB-to-L formula."""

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
    raise AssertionError("Deterministic Pillow grayscale collision search failed.")


def _make_grayscale_collision_sources(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True)
    left_color, right_color = _find_grayscale_collision()
    left = root / "grayscale-left.png"
    right = root / "grayscale-right.png"
    Image.new("RGB", (13, 11), left_color).save(
        left,
        format="PNG",
        compress_level=1,
    )
    Image.new("RGB", (13, 11), right_color).save(
        right,
        format="PNG",
        compress_level=6,
    )
    return left, right


def _prepare(
    source: Path,
    output: Path,
    *,
    metadata: SourceMetadata | None = None,
    seed: int = 1234,
    failure_hook=None,
) -> RootManifest:
    return prepare_dataset(
        source_root=source,
        metadata=metadata or _metadata(),
        output_root=output,
        seed=seed,
        train_ratio=0.6,
        validation_ratio=0.2,
        test_ratio=0.2,
        near_duplicate_threshold=4,
        _failure_hook=failure_hook,
    )


def _manifest_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*.json"))
    }


def _source_evidence(root: Path) -> dict[str, tuple[str, bytes]]:
    return {
        path.relative_to(root).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.read_bytes(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _read_split(output: Path, split: str) -> SplitManifest:
    return SplitManifest.model_validate_json(
        (output / "manifests" / f"{split}.json").read_text(encoding="utf-8")
    )


def _all_entries(output: Path):
    return [
        entry
        for split in ("train", "validation", "test")
        for entry in _read_split(output, split).entries
    ]


def _reencode_same_pixels(path: Path) -> None:
    before = path.read_bytes()
    with Image.open(path) as image:
        expected_pixels = list(image.convert("RGB").getdata())
        image.convert("RGB").save(path, format="PNG", compress_level=0)
    with Image.open(path) as image:
        assert list(image.convert("RGB").getdata()) == expected_pixels
    assert path.read_bytes() != before


def _rewrite_manifest_evidence(
    output: Path,
    root: RootManifest,
    manifests: dict[str, SplitManifest],
) -> None:
    entries = [
        entry for split in ("train", "validation", "test") for entry in manifests[split].entries
    ]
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
        manifest.entries.sort(key=lambda entry: entry.source_id)
        write_canonical_json(output / "manifests" / f"{split}.json", manifest)
    write_canonical_json(output / "manifest.json", root)


def _coordinate_grayscale_cross_split_tampering(output: Path) -> str:
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    manifests = {split: _read_split(output, split) for split in ("train", "validation", "test")}
    entries = [
        entry for split in ("train", "validation", "test") for entry in manifests[split].entries
    ]
    by_grayscale: dict[str, list[Any]] = {}
    for entry in entries:
        by_grayscale.setdefault(entry.prepared_grayscale_sha256, []).append(entry)
    grayscale_hash, collision = next(
        (content_hash, members)
        for content_hash, members in by_grayscale.items()
        if len(members) >= 2
    )
    moved = collision[0]
    source_split = moved.split
    split_order: tuple[SplitName, ...] = ("test", "validation", "train")
    destination_split: SplitName = next(split for split in split_order if split != source_split)
    manifests[source_split].entries.remove(moved)
    for attribute, suffix in (
        ("rgb_output_path", "_after.png"),
        ("grayscale_output_path", "_before.png"),
    ):
        old_path = output / getattr(moved, attribute)
        new_relative = f"{destination_split}/{moved.source_id}{suffix}"
        new_path = output / new_relative
        new_path.parent.mkdir(exist_ok=True)
        old_path.rename(new_path)
        setattr(moved, attribute, new_relative)
    moved.split = destination_split
    manifests[destination_split].entries.append(moved)

    entries = [
        entry for split in ("train", "validation", "test") for entry in manifests[split].entries
    ]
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
        manifest.entries.sort(key=lambda entry: entry.source_id)
        write_canonical_json(output / "manifests" / f"{split}.json", manifest)
    write_canonical_json(output / "manifest.json", root)
    return grayscale_hash


def test_identical_runs_have_byte_identical_manifests_and_hashes(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)

    first = _prepare(source, tmp_path / "first")
    second = _prepare(source, tmp_path / "second")

    assert _manifest_bytes(tmp_path / "first") == _manifest_bytes(tmp_path / "second")
    assert first.canonical_split_hash == second.canonical_split_hash


def test_changed_seed_changes_recorded_evidence_and_split_hash(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source, count=15)

    first = _prepare(source, tmp_path / "first", seed=10)
    second = _prepare(source, tmp_path / "second", seed=11)

    assert first.seed == 10
    assert second.seed == 11
    assert first.canonical_split_hash != second.canonical_split_hash


def test_source_tree_remains_byte_identical_and_in_place(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    before = _source_evidence(source)

    _prepare(source, tmp_path / "prepared")

    assert _source_evidence(source) == before


def test_group_members_never_cross_splits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    groups = {
        "source_00.png": "subject-a",
        "nested/source_01.png": "subject-a",
        "source_02.png": "subject-b",
        "nested/source_03.png": "subject-b",
    }

    _prepare(source, tmp_path / "prepared", metadata=_metadata(groups))

    assignments: dict[str, set[str]] = {}
    for entry in _all_entries(tmp_path / "prepared"):
        if entry.group_id is not None:
            assignments.setdefault(entry.group_id, set()).add(entry.split)
    assert set(assignments) == {"subject-a", "subject-b"}
    assert all(len(splits) == 1 for splits in assignments.values())


def test_exact_duplicate_bytes_are_one_split_unit(tmp_path: Path) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    duplicate = source / "duplicate.png"
    shutil.copyfile(paths[0], duplicate)

    manifest = _prepare(source, tmp_path / "prepared")
    entries = _all_entries(tmp_path / "prepared")
    duplicate_hash = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    duplicate_splits = {entry.split for entry in entries if entry.source_sha256 == duplicate_hash}

    assert len(duplicate_splits) == 1
    assert len(manifest.duplicate_evidence.source_bytes) == 1
    assert manifest.duplicate_evidence.source_bytes[0].content_sha256 == duplicate_hash
    assert manifest.duplicate_evidence.source_bytes[0].content_kind == "source_bytes"
    assert len(manifest.duplicate_evidence.prepared_rgb) == 1
    assert manifest.duplicate_evidence.prepared_rgb[0].content_kind == "prepared_rgb"
    assert len(manifest.duplicate_evidence.prepared_grayscale) == 1
    assert manifest.duplicate_evidence.prepared_grayscale[0].content_kind == "prepared_grayscale"


def test_conflicting_duplicate_group_metadata_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    shutil.copyfile(paths[0], source / "duplicate.png")
    metadata = _metadata(
        {
            "source_00.png": "group-a",
            "duplicate.png": "group-b",
        }
    )

    with pytest.raises(DataPreparationError, match="conflicting explicit group"):
        _prepare(source, tmp_path / "prepared", metadata=metadata)
    assert not (tmp_path / "prepared").exists()


def test_grayscale_duplicate_collision_is_one_transitive_split_unit(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    left_path, right_path = _make_grayscale_collision_sources(source)
    output = tmp_path / "prepared"

    manifest = _prepare(source, output)
    entries = _all_entries(output)
    left = next(entry for entry in entries if entry.source_relative_path == left_path.name)
    right = next(entry for entry in entries if entry.source_relative_path == right_path.name)
    units = build_split_units(entries)
    collision_unit = next(
        unit
        for unit in units
        if {entries[index].source_id for index in unit.member_indexes}
        == {left.source_id, right.source_id}
    )

    assert left.source_sha256 != right.source_sha256
    assert left.prepared_rgb_sha256 != right.prepared_rgb_sha256
    assert left.prepared_grayscale_sha256 == right.prepared_grayscale_sha256
    assert left.split == right.split
    assert len(collision_unit.member_indexes) == 2
    assert manifest.duplicate_evidence.source_bytes == []
    assert manifest.duplicate_evidence.prepared_rgb == []
    assert len(manifest.duplicate_evidence.prepared_grayscale) == 1
    record = manifest.duplicate_evidence.prepared_grayscale[0]
    assert record.content_sha256 == left.prepared_grayscale_sha256
    assert record.source_ids == sorted([left.source_id, right.source_id])
    assert record.content_kind == "prepared_grayscale"


def test_grayscale_duplicate_relations_are_transitive_across_all_identities() -> None:
    def value(character: str) -> str:
        return character * 64

    sources: list[Any] = [
        SimpleNamespace(
            source_id="a",
            group_id="explicit-group",
            source_sha256=value("1"),
            prepared_rgb_sha256=value("2"),
            prepared_grayscale_sha256=value("3"),
        ),
        SimpleNamespace(
            source_id="b",
            group_id="explicit-group",
            source_sha256=value("4"),
            prepared_rgb_sha256=value("5"),
            prepared_grayscale_sha256=value("6"),
        ),
        SimpleNamespace(
            source_id="c",
            group_id=None,
            source_sha256=value("7"),
            prepared_rgb_sha256=value("8"),
            prepared_grayscale_sha256=value("6"),
        ),
        SimpleNamespace(
            source_id="d",
            group_id=None,
            source_sha256=value("9"),
            prepared_rgb_sha256=value("8"),
            prepared_grayscale_sha256=value("a"),
        ),
    ]

    units = build_split_units(sources)

    assert len(units) == 1
    assert units[0].member_indexes == (0, 1, 2, 3)


def test_grayscale_duplicate_conflicting_groups_fail_before_staging(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    left, right = _make_grayscale_collision_sources(source)
    before = _source_evidence(source)
    output = tmp_path / "prepared"
    metadata = _metadata(
        {
            left.name: "group-a",
            right.name: "group-b",
        }
    )

    with pytest.raises(DataPreparationError) as error:
        _prepare(source, output, metadata=metadata)

    message = str(error.value)
    assert "prepared grayscale hash" in message
    assert "group-a" in message
    assert "group-b" in message
    assert any(token.isalnum() and len(token) == 64 for token in message.replace(":", " ").split())
    assert _source_evidence(source) == before
    assert not output.exists()
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_grayscale_duplicate_evidence_is_byte_identical_across_runs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_grayscale_collision_sources(source)

    first = _prepare(source, tmp_path / "first")
    second = _prepare(source, tmp_path / "second")

    assert first.duplicate_evidence == second.duplicate_evidence
    assert _manifest_bytes(tmp_path / "first") == _manifest_bytes(tmp_path / "second")


def test_grayscale_duplicate_evidence_is_independently_recomputed(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_grayscale_collision_sources(source)
    output = tmp_path / "prepared"
    manifest = _prepare(source, output)
    entries = _all_entries(output)

    manifest.duplicate_evidence.prepared_grayscale = []
    manifest.canonical_split_hash = canonical_split_hash(manifest, entries)
    write_canonical_json(output / "manifest.json", manifest)

    with pytest.raises(DataValidationError, match="Duplicate evidence disagrees"):
        validate_prepared_dataset(output)


@pytest.mark.parametrize("seed", [0, 1, 2, 17, 2026, 999_999])
def test_grayscale_duplicate_changing_seed_cannot_separate_inputs(
    tmp_path: Path,
    seed: int,
) -> None:
    source = tmp_path / "source"
    _make_grayscale_collision_sources(source)
    output = tmp_path / f"prepared-{seed}"

    _prepare(source, output, seed=seed)
    entries = _all_entries(output)

    assert len({entry.prepared_grayscale_sha256 for entry in entries}) == 1
    assert len({entry.split for entry in entries}) == 1


def test_near_duplicate_report_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)

    first = _prepare(source, tmp_path / "first")
    second = _prepare(source, tmp_path / "second")

    assert first.near_duplicates == second.near_duplicates
    assert first.near_duplicates.pairs == sorted(
        first.near_duplicates.pairs,
        key=lambda pair: (pair.left_source_id, pair.right_source_id),
    )


@pytest.mark.parametrize(
    ("ratios", "message"),
    [
        ((0.5, 0.3, 0.3), "sum to 1"),
        ((-0.1, 0.6, 0.5), "greater than or equal to 0"),
        ((0.0, 0.5, 0.5), "train ratio"),
    ],
)
def test_ratio_validation(
    tmp_path: Path,
    ratios: tuple[float, float, float],
    message: str,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    with pytest.raises(DataPreparationError, match=message):
        prepare_dataset(
            source_root=source,
            metadata=_metadata(),
            output_root=tmp_path / "prepared",
            seed=1,
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2],
            near_duplicate_threshold=4,
        )


def test_collection_with_only_corrupt_images_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "corrupt.png").write_bytes(b"not a png")

    with pytest.raises(DataPreparationError, match="No decodable supported source images"):
        _prepare(source, tmp_path / "prepared")


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_name": " "},
        {"source_reference": ""},
        {"license": ""},
        {"preprocessing_version": ""},
        {"license": "not a complete identifier!", "license_reference": None},
    ],
)
def test_missing_or_blank_provenance_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _metadata(**overrides)


def test_path_normalization_and_casefold_collisions_are_rejected() -> None:
    with pytest.raises(DataPreparationError, match="Case-fold-colliding"):
        validate_unique_normalized_paths(["Folder/Image.png", "folder/image.png"])


def test_non_empty_output_is_rejected_without_mutation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(DataPreparationError, match="existing output path"):
        _prepare(source, output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_injected_failure_publishes_nothing_and_cleans_owned_staging(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"

    def fail_after_manifest(phase: str) -> None:
        if phase == "manifests-written":
            raise RuntimeError("injected failure")

    with pytest.raises(DataPreparationError, match="injected failure"):
        _prepare(source, output, failure_hook=fail_after_manifest)
    assert not output.exists()
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_cleanup_never_touches_unrelated_staging_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    unrelated = tmp_path / ".image-colorizer-staging-unrelated"
    unrelated.mkdir()
    sentinel = unrelated / "sentinel.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    def fail(phase: str) -> None:
        if phase == "staging-created":
            raise RuntimeError("injected failure")

    with pytest.raises(DataPreparationError):
        _prepare(source, tmp_path / "prepared", failure_hook=fail)
    assert sentinel.read_text(encoding="utf-8") == "untouched"


def test_source_snapshot_rejects_same_pixel_reencoding_before_writing(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    output = tmp_path / "prepared"
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()

    def reencode_after_discovery(phase: str) -> None:
        if phase == "staging-created":
            _reencode_same_pixels(paths[0])

    with pytest.raises(DataPreparationError, match="snapshot changed"):
        _prepare(source, output, failure_hook=reencode_after_discovery)
    assert not output.exists()
    assert unrelated.is_dir()
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_source_snapshot_rejects_added_file_after_staged_validation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"

    def add_source(phase: str) -> None:
        if phase == "staged-validated":
            _pattern_image(99).save(source / "added.png", format="PNG")

    with pytest.raises(DataPreparationError, match="Source file set changed"):
        _prepare(source, output, failure_hook=add_source)
    assert not output.exists()
    assert (source / "added.png").is_file()
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


@pytest.mark.parametrize("operation", ["remove", "rename"])
def test_source_snapshot_rejects_removed_or_renamed_source(
    tmp_path: Path,
    operation: str,
) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    output = tmp_path / "prepared"

    def mutate_source_set(phase: str) -> None:
        if phase != "staged-validated":
            return
        if operation == "remove":
            paths[0].unlink()
        else:
            paths[0].rename(paths[0].with_name("renamed.png"))

    with pytest.raises(DataPreparationError, match="Source file set changed"):
        _prepare(source, output, failure_hook=mutate_source_set)
    assert not output.exists()
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_source_snapshot_rechecks_after_staged_validation_before_publication(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    output = tmp_path / "prepared"

    def mutate_at_last_hook(phase: str) -> None:
        if phase == "before-publication":
            _reencode_same_pixels(paths[0])

    with pytest.raises(DataPreparationError, match="snapshot changed"):
        _prepare(source, output, failure_hook=mutate_at_last_hook)
    assert not output.exists()
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_source_bound_validation_rejects_same_pixel_source_tampering(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)

    _reencode_same_pixels(paths[0])

    prepared_only = validate_prepared_dataset(output)
    assert prepared_only.source_verified is False
    with pytest.raises(DataValidationError, match="source_sha256 mismatch"):
        validate_prepared_dataset(output, source_root=source)


def test_source_bound_validation_rejects_source_pixel_tampering(tmp_path: Path) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)

    _pattern_image(200).save(paths[0], format="PNG", compress_level=6)

    with pytest.raises(DataValidationError, match="source_sha256 mismatch"):
        validate_prepared_dataset(output, source_root=source)


@pytest.mark.parametrize("mutation", ["missing", "extra", "rename"])
def test_source_bound_validation_requires_exact_source_path_set(
    tmp_path: Path,
    mutation: str,
) -> None:
    source = tmp_path / "source"
    paths = _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)

    if mutation == "missing":
        paths[0].unlink()
    elif mutation == "extra":
        _pattern_image(100).save(source / "extra.png", format="PNG")
    else:
        paths[0].rename(paths[0].with_name("renamed.png"))

    with pytest.raises(DataValidationError, match="Source-bound path set mismatch"):
        validate_prepared_dataset(output, source_root=source)


def test_source_bound_validation_rejects_group_mapping_disagreement(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    metadata = _metadata({"source_00.png": "original-group"})
    _prepare(source, output, metadata=metadata)
    root_path = output / "manifest.json"
    root = RootManifest.model_validate_json(root_path.read_text(encoding="utf-8"))
    root.source_metadata.source_to_group_mapping["source_00.png"] = "tampered-group"
    root.canonical_split_hash = canonical_split_hash(root, _all_entries(output))
    write_canonical_json(root_path, root)

    with pytest.raises(DataValidationError, match="group_id disagrees"):
        validate_prepared_dataset(output, source_root=source)


def test_existing_empty_output_directory_is_rejected_and_preserved(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    output.mkdir()

    with pytest.raises(DataPreparationError, match="existing output path"):
        _prepare(source, output)
    assert output.is_dir()
    assert list(output.iterdir()) == []


def test_existing_output_file_is_rejected_and_preserved(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    output.write_text("caller-owned", encoding="utf-8")

    with pytest.raises(DataPreparationError, match="existing output path"):
        _prepare(source, output)
    assert output.read_text(encoding="utf-8") == "caller-owned"


def test_existing_output_symlink_is_rejected_and_preserved(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    target = tmp_path / "target"
    target.mkdir()
    output = tmp_path / "prepared"
    try:
        output.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are not available: {exc}")

    with pytest.raises(DataPreparationError, match="existing output path"):
        _prepare(source, output)
    assert output.is_symlink()
    assert target.is_dir()


def test_publication_race_preserves_caller_created_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    sentinel = output / "caller.txt"

    def create_destination(phase: str) -> None:
        if phase == "before-publication":
            output.mkdir()
            sentinel.write_text("caller-owned", encoding="utf-8")

    with pytest.raises(DataPreparationError, match="appeared during preparation"):
        _prepare(source, output, failure_hook=create_destination)
    assert sentinel.read_text(encoding="utf-8") == "caller-owned"
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_injected_publication_rename_failure_cleans_only_owned_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    sentinel = unrelated / "sentinel.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    def fail_publication(staging: Path, destination: Path) -> None:
        raise OSError(f"injected rename failure: {staging} -> {destination}")

    monkeypatch.setattr(
        preparation_module,
        "publish_staging_no_replace",
        fail_publication,
    )
    with pytest.raises(DataPreparationError, match="injected rename failure"):
        _prepare(source, output)
    assert not output.exists()
    assert sentinel.read_text(encoding="utf-8") == "untouched"
    assert not list(tmp_path.glob(".image-colorizer-staging-*"))


def test_near_duplicate_workload_boundary() -> None:
    assert near_duplicate_comparison_count(448) == 100_128
    assert validate_near_duplicate_workload(448) == 448
    assert validate_near_duplicate_workload(449) == 449
    with pytest.raises(ValueError, match="source guard"):
        validate_near_duplicate_workload(MAX_NEAR_DUPLICATE_SOURCES + 1)


def test_near_duplicate_workload_evidence_is_versioned_and_validated(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    manifest = _prepare(source, output)

    assert manifest.near_duplicates.strategy == "exact-dhash-bktree-v1"
    assert manifest.near_duplicates.source_count == 9
    assert 1 <= manifest.near_duplicates.index_node_count <= 9
    assert manifest.near_duplicates.distance_evaluations > 0
    assert (
        manifest.near_duplicates.distance_evaluations
        <= manifest.near_duplicates.distance_evaluation_limit
    )

    manifest.near_duplicates.distance_evaluations -= 1
    manifest.canonical_split_hash = canonical_split_hash(
        manifest,
        _all_entries(output),
    )
    write_canonical_json(output / "manifest.json", manifest)
    with pytest.raises(DataValidationError, match="workload evidence"):
        validate_prepared_dataset(output)


def test_code_sha_provenance_returns_expected_source_checkout_sha() -> None:
    checkout = Path(__file__).resolve().parents[1]
    expected = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert resolve_code_sha(checkout) == expected


def test_code_sha_provenance_returns_none_without_git_executable() -> None:
    checkout = Path(__file__).resolve().parents[1]
    assert resolve_code_sha(checkout, git_executable="missing-git-executable") is None


def test_code_sha_provenance_returns_none_for_installed_package_outside_git(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "installed"
    (package_root / "image_colorizer").mkdir(parents=True)
    (package_root / "pyproject.toml").write_text("[project]\nname='example'\n")

    assert resolve_code_sha(package_root) is None


def test_code_sha_provenance_rejects_unrelated_enclosing_git_repository(
    tmp_path: Path,
) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "init"], cwd=outer, check=True, capture_output=True)
    package_root = outer / "site-packages" / "example"
    (package_root / "image_colorizer").mkdir(parents=True)
    (package_root / "pyproject.toml").write_text("[project]\nname='example'\n")

    assert resolve_code_sha(package_root) is None


def test_code_sha_provenance_rejects_invalid_git_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_root = tmp_path / "checkout"
    (package_root / "image_colorizer").mkdir(parents=True)
    (package_root / ".git").mkdir()
    (package_root / "pyproject.toml").write_text("[project]\nname='example'\n")

    outputs = iter([str(package_root), "not-a-valid-sha"])

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 0, next(outputs), "")

    monkeypatch.setattr(preparation_module.subprocess, "run", fake_run)
    assert resolve_code_sha(package_root) is None


def test_manifest_entry_tampering_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    split = _read_split(output, "train")
    split.entries[0].source_sha256 = "f" * 64
    write_canonical_json(output / "manifests" / "train.json", split)

    with pytest.raises(
        DataValidationError,
        match=r"deterministic algorithm|split hash mismatch",
    ):
        validate_prepared_dataset(output)


def test_prepared_file_tampering_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    entry = _all_entries(output)[0]
    (output / entry.rgb_output_path).write_bytes(b"tampered")

    with pytest.raises(DataValidationError, match="RGB hash mismatch"):
        validate_prepared_dataset(output)


def test_missing_prepared_file_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    entry = _all_entries(output)[0]
    (output / entry.grayscale_output_path).unlink()

    with pytest.raises(DataValidationError, match="missing"):
        validate_prepared_dataset(output)


def test_cross_split_group_leakage_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    train = _read_split(output, "train")
    validation = _read_split(output, "validation")
    train.entries[0].group_id = "tampered-shared-group"
    validation.entries[0].group_id = "tampered-shared-group"
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    root.source_metadata.source_to_group_mapping[train.entries[0].source_relative_path] = (
        "tampered-shared-group"
    )
    root.source_metadata.source_to_group_mapping[validation.entries[0].source_relative_path] = (
        "tampered-shared-group"
    )
    write_canonical_json(output / "manifests" / "train.json", train)
    write_canonical_json(output / "manifests" / "validation.json", validation)
    write_canonical_json(output / "manifest.json", root)

    with pytest.raises(DataValidationError, match=r"group_id.*crosses splits"):
        validate_prepared_dataset(output)


def test_grayscale_duplicate_prepared_only_validation_rejects_coordinated_tampering(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_grayscale_collision_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)

    grayscale_hash = _coordinate_grayscale_cross_split_tampering(output)

    with pytest.raises(
        DataValidationError,
        match=rf"prepared grayscale SHA-256.*{grayscale_hash}.*crosses splits",
    ):
        validate_prepared_dataset(output)


def test_grayscale_duplicate_source_bound_validation_rejects_cross_split_tampering(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_grayscale_collision_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)

    grayscale_hash = _coordinate_grayscale_cross_split_tampering(output)

    with pytest.raises(
        DataValidationError,
        match=rf"prepared grayscale SHA-256.*{grayscale_hash}.*crosses splits",
    ):
        validate_prepared_dataset(output, source_root=source)


def test_coordinated_split_reassignment_is_rejected_after_hash_recomputation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    manifests = {split: _read_split(output, split) for split in ("train", "validation", "test")}
    original_split = next(
        split for split in ("train", "validation", "test") if manifests[split].entries
    )
    split_order: tuple[SplitName, ...] = ("test", "validation", "train")
    destination_split: SplitName = next(split for split in split_order if split != original_split)
    entry = manifests[original_split].entries.pop(0)
    for attribute, suffix in (
        ("rgb_output_path", "_after.png"),
        ("grayscale_output_path", "_before.png"),
    ):
        old_path = output / getattr(entry, attribute)
        new_relative = f"{destination_split}/{entry.source_id}{suffix}"
        new_path = output / new_relative
        new_path.parent.mkdir(exist_ok=True)
        old_path.rename(new_path)
        setattr(entry, attribute, new_relative)
    entry.split = destination_split
    manifests[destination_split].entries.append(entry)
    _rewrite_manifest_evidence(output, root, manifests)

    with pytest.raises(DataValidationError, match="deterministic algorithm"):
        validate_prepared_dataset(output)


def test_tampered_source_id_is_rejected_after_output_and_hash_recomputation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    manifests = {split: _read_split(output, split) for split in ("train", "validation", "test")}
    manifest = next(item for item in manifests.values() if item.entries)
    entry = manifest.entries[0]
    original_id = entry.source_id
    entry.source_id = f"tampered-{original_id}"
    for attribute, suffix in (
        ("rgb_output_path", "_after.png"),
        ("grayscale_output_path", "_before.png"),
    ):
        old_path = output / getattr(entry, attribute)
        new_relative = f"{entry.split}/{entry.source_id}{suffix}"
        old_path.rename(output / new_relative)
        setattr(entry, attribute, new_relative)
    _rewrite_manifest_evidence(output, root, manifests)

    with pytest.raises(DataValidationError, match="source_id is not canonical"):
        validate_prepared_dataset(output)


def test_tampered_root_group_mapping_and_entries_are_rejected(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    manifests = {split: _read_split(output, split) for split in ("train", "validation", "test")}
    entries = [entry for manifest in manifests.values() for entry in manifest.entries]
    selected = next(
        (left, right) for left in entries for right in entries if left.split != right.split
    )
    for entry in selected:
        entry.group_id = "tampered-shared-group"
        root.source_metadata.source_to_group_mapping[entry.source_relative_path] = (
            "tampered-shared-group"
        )
    root.group_count = 1
    _rewrite_manifest_evidence(output, root, manifests)

    with pytest.raises(DataValidationError, match=r"group_id.*crosses splits"):
        validate_prepared_dataset(output)


def test_alternate_split_manifest_location_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    entries = _all_entries(output)
    alternate = output / "manifests" / "alternate-train.json"
    (output / "manifests" / "train.json").rename(alternate)
    root.split_manifests["train"] = "manifests/alternate-train.json"
    root.canonical_split_hash = canonical_split_hash(root, entries)
    write_canonical_json(output / "manifest.json", root)

    with pytest.raises(DataValidationError, match="must be exactly"):
        validate_prepared_dataset(output)


def test_schema_2_split_v1_manifest_is_rejected_as_unsupported(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root_path = output / "manifest.json"
    raw = json.loads(root_path.read_text(encoding="utf-8"))
    raw["schema_version"] = 2
    raw["preparation_algorithm_version"] = "deterministic-png-split-v1"
    write_canonical_json(root_path, raw)

    with pytest.raises(
        DataValidationError,
        match=r"Unsupported manifest schema version 2.*expected 4",
    ):
        validate_prepared_dataset(output)


def test_changed_seed_with_unchanged_assignments_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source, count=15)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    entries = _all_entries(output)
    units = build_split_units(entries)
    candidate_seed = next(
        seed
        for seed in range(root.seed + 1, root.seed + 1000)
        if any(
            entry.split
            != assign_split_units(
                units,
                seed=seed,
                ratios=root.requested_ratios,
            )[index]
            for index, entry in enumerate(entries)
        )
    )
    root.seed = candidate_seed
    root.canonical_split_hash = canonical_split_hash(root, entries)
    write_canonical_json(output / "manifest.json", root)

    with pytest.raises(DataValidationError, match="deterministic algorithm"):
        validate_prepared_dataset(output)


def test_split_hash_mismatch_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    root = RootManifest.model_validate_json((output / "manifest.json").read_text(encoding="utf-8"))
    root.canonical_split_hash = "0" * 64
    write_canonical_json(output / "manifest.json", root)

    with pytest.raises(DataValidationError, match="split hash mismatch"):
        validate_prepared_dataset(output)


def test_absolute_manifest_path_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    split_path = output / "manifests" / "train.json"
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    raw["entries"][0]["source_relative_path"] = "C:/private/source.png"
    write_canonical_json(split_path, raw)

    with pytest.raises(DataValidationError, match="Invalid manifest"):
        validate_prepared_dataset(output)


def test_unexpected_file_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)
    (output / "unexpected.txt").write_text("unexpected", encoding="utf-8")

    with pytest.raises(DataValidationError, match="unexpected file"):
        validate_prepared_dataset(output)


def test_validator_accepts_complete_prepared_dataset(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    manifest = _prepare(source, output)

    summary = validate_prepared_dataset(output)

    assert summary.valid is True
    assert summary.schema_version == 4
    assert summary.preparation_algorithm_version == "deterministic-png-split-v3"
    assert summary.canonical_split_hash == manifest.canonical_split_hash
    assert summary.source_count == 9
    assert summary.source_verified is False
    assert summary.source_files_verified == 0
    assert summary.selection_bound is False
    assert summary.selection_verified is False
    assert summary.assignment_verified is True

    source_summary = validate_prepared_dataset(output, source_root=source)
    assert source_summary.source_verified is True
    assert source_summary.source_files_verified == 9
    assert source_summary.selection_bound is False
    assert source_summary.selection_verified is False
    assert source_summary.assignment_verified is True


def test_paired_dataset_loads_each_prepared_split(tmp_path: Path) -> None:
    from dataset import PairedImageDataset

    source = tmp_path / "source"
    _make_sources(source)
    output = tmp_path / "prepared"
    _prepare(source, output)

    for split in ("train", "validation", "test"):
        dataset = PairedImageDataset(output / split)
        grayscale, target = dataset[0]
        assert grayscale.shape[0] == 1
        assert target.shape[0] == 3


def test_prepare_and_validate_cli_emit_machine_readable_json(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_sources(source)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(_metadata().model_dump(mode="json")),
        encoding="utf-8",
    )
    output = tmp_path / "prepared"

    prepare_result = runner.invoke(
        app,
        [
            "prepare",
            "--source",
            str(source),
            "--metadata",
            str(metadata_path),
            "--output",
            str(output),
            "--seed",
            "22",
            "--train-ratio",
            "0.6",
            "--val-ratio",
            "0.2",
            "--test-ratio",
            "0.2",
        ],
    )
    assert prepare_result.exit_code == 0, prepare_result.output
    prepare_summary = json.loads(prepare_result.stdout)
    assert prepare_summary["source_count"] == 9
    assert prepare_summary["schema_version"] == 4
    assert prepare_summary["preparation_algorithm_version"] == "deterministic-png-split-v3"

    validation_result = runner.invoke(
        app,
        ["validate-data", "--prepared", str(output)],
    )
    assert validation_result.exit_code == 0, validation_result.output
    validation_summary = json.loads(validation_result.stdout)
    assert validation_summary["valid"] is True
    assert validation_summary["schema_version"] == 4
    assert validation_summary["preparation_algorithm_version"] == "deterministic-png-split-v3"
    assert validation_summary["source_verified"] is False
    assert validation_summary["selection_bound"] is False
    assert validation_summary["selection_verified"] is False
    assert validation_summary["canonical_split_hash"] == prepare_summary["canonical_split_hash"]

    source_validation_result = runner.invoke(
        app,
        [
            "validate-data",
            "--prepared",
            str(output),
            "--source",
            str(source),
        ],
    )
    assert source_validation_result.exit_code == 0, source_validation_result.output
    source_validation_summary = json.loads(source_validation_result.stdout)
    assert source_validation_summary["source_verified"] is True
    assert source_validation_summary["source_files_verified"] == 9
    assert source_validation_summary["selection_bound"] is False
    assert source_validation_summary["selection_verified"] is False


def test_prepare_cli_returns_nonzero_actionable_failure(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "prepare",
            "--source",
            str(tmp_path / "missing"),
            "--metadata",
            str(tmp_path / "missing.json"),
            "--output",
            str(tmp_path / "prepared"),
        ],
    )
    assert result.exit_code != 0
    assert "Metadata file does not exist" in result.stderr
    assert result.stdout == ""


def test_cli_help_lists_prepare_and_validate_data() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "prepare" in result.stdout
    assert "validate-data" in result.stdout
