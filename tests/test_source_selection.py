"""Authoritative color-target selection contract tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from image_colorizer.data_preparation.canonical import canonical_json_bytes, sha256_bytes
from image_colorizer.data_preparation.preparation import DataPreparationError, prepare_dataset
from image_colorizer.data_preparation.schemas import SourceMetadata
from image_colorizer.data_preparation.source_selection import (
    SourceSelectionError,
    chroma_suitability,
    create_source_selection,
    validate_source_selection,
)
from image_colorizer.data_preparation.validation import (
    DataValidationError,
    validate_prepared_dataset,
)


def _image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (8, 6)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _metadata() -> SourceMetadata:
    return SourceMetadata(
        source_name="generated-test-data",
        source_version="1",
        source_reference="local://generated",
        license="CC0-1.0",
        license_reference=None,
        retrieval_date=date(2026, 7, 28),
        preprocessing_version="source-selection-test-v1",
    )


def test_suffix_pair_selects_only_after_with_case_and_mixed_extensions(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _image(source / "Album" / "Scene_BeFoRe.PNG", (79, 79, 79))
    _image(source / "Album" / "Scene_AfTeR.jpg", (150, 50, 30))

    selection = create_source_selection(source)

    assert selection.pair_audit_summary.valid_pair_count == 1
    assert selection.pair_audit_summary.before_role_count == 1
    assert selection.selected_normalized_paths == ["Album/Scene_AfTeR.jpg"]
    assert selection.excluded_files[0].reason == "LEGACY_BEFORE_INPUT"


def test_directory_role_pair_and_invalid_statuses(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _image(source / "before" / "valid.png", (79, 79, 79))
    _image(source / "after" / "valid.JPG", (150, 50, 30))
    _image(source / "before" / "wrong-size.png", (50, 50, 50), (8, 8))
    _image(source / "after" / "wrong-size.png", (10, 120, 40), (9, 8))
    _image(source / "before" / "not-gray.png", (20, 30, 40))
    _image(source / "after" / "not-gray.png", (80, 30, 10))
    _image(source / "before" / "gray-target.png", (60, 60, 60))
    _image(source / "after" / "gray-target.png", (70, 70, 70))
    _image(source / "before" / "orphan.png", (40, 40, 40))

    selection = create_source_selection(source)
    statuses = {record.status for record in selection.pair_records}

    assert statuses == {
        "VALID_PAIR",
        "DIMENSION_MISMATCH",
        "BEFORE_NOT_GRAYSCALE",
        "AFTER_NOT_COLOR_TARGET",
        "ORPHAN_BEFORE",
    }
    assert selection.pair_audit_summary.unresolved_invalid_pair_count == 4


def test_ambiguous_pair_is_rejected_without_guessing(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _image(source / "scene_before.png", (50, 50, 50))
    _image(source / "scene-before.jpg", (50, 50, 50))
    _image(source / "scene_after.png", (100, 20, 10))

    with pytest.raises(SourceSelectionError, match="no authoritative targets"):
        create_source_selection(source)


def test_chroma_policy_classifies_boundary_categories() -> None:
    grayscale = chroma_suitability(Image.new("RGB", (2, 2), (80, 80, 80)))
    low = chroma_suitability(Image.new("RGB", (100, 1), (80, 81, 80)))
    chromatic = chroma_suitability(Image.new("RGB", (2, 2), (255, 0, 0)))
    boundary = chroma_suitability(Image.new("RGB", (1, 1), (8, 0, 0)))

    assert grayscale.classification == "EXACT_GRAYSCALE_TARGET"
    assert low.classification == "LOW_CHROMA_TARGET"
    assert chromatic.classification == "COLOR_TARGET"
    assert boundary.pixels_exceeding_threshold_percent == 100.0


def test_reviewed_exact_grayscale_override_is_explicit(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _image(source / "gray.png", (20, 20, 20))
    _image(source / "color.png", (20, 40, 80))

    selection = create_source_selection(source, reviewed_include_paths=["gray.png"])

    assert selection.exact_grayscale_selected_count == 1
    assert selection.reviewed_exact_grayscale_selected_count == 1


def test_reviewed_group_mapping_binds_selected_alternate_exports(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _image(source / "one.png", (20, 40, 80))
    _image(source / "other" / "two.png", (20, 40, 80))

    selection = create_source_selection(
        source,
        reviewed_group_mapping={
            "one.png": "reviewed-alternate-export",
            "other/two.png": "reviewed-alternate-export",
        },
    )

    assert set(selection.selected_to_group_mapping.values()) == {"reviewed-alternate-export"}


def test_selection_tampering_and_source_drift_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _image(source / "color.png", (20, 40, 80))
    selection = create_source_selection(source)
    tampered = selection.model_copy(update={"selected_set_hash": "0" * 64})

    with pytest.raises(SourceSelectionError, match="disagrees"):
        validate_source_selection(source, tampered)

    _image(source / "color.png", (80, 40, 20))
    with pytest.raises(SourceSelectionError, match="disagrees"):
        validate_source_selection(source, selection)


def test_selection_bound_preparation_rejects_manifest_without_hash(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _image(source / "color.png", (20, 40, 80))
    selection = create_source_selection(source)

    with pytest.raises(DataPreparationError, match="selection_manifest_sha256"):
        prepare_dataset(
            source_root=source,
            metadata=_metadata(),
            output_root=tmp_path / "prepared",
            seed=1,
            train_ratio=1.0,
            validation_ratio=0.0,
            test_ratio=0.0,
            near_duplicate_threshold=0,
            selection_manifest=selection,
        )


def test_selection_bound_and_verified_are_distinct_assurances(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _image(source / "color.png", (20, 40, 80))
    selection = create_source_selection(source)
    selection_sha = sha256_bytes(canonical_json_bytes(selection))
    prepared = tmp_path / "prepared"
    prepare_dataset(
        source_root=source,
        metadata=_metadata(),
        output_root=prepared,
        seed=1,
        train_ratio=1.0,
        validation_ratio=0.0,
        test_ratio=0.0,
        near_duplicate_threshold=0,
        selection_manifest=selection,
        selection_manifest_sha256=selection_sha,
    )

    prepared_only = validate_prepared_dataset(prepared)
    assert prepared_only.selection_bound is True
    assert prepared_only.selection_verified is False
    assert prepared_only.source_verified is False

    with pytest.raises(
        DataValidationError,
        match="--selection evidence is required",
    ):
        validate_prepared_dataset(prepared, source_root=source)

    source_bound = validate_prepared_dataset(
        prepared,
        source_root=source,
        selection_manifest=selection,
        selection_manifest_sha256=selection_sha,
    )
    assert source_bound.selection_bound is True
    assert source_bound.selection_verified is True
    assert source_bound.source_verified is True
