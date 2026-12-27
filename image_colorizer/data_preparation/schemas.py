"""Versioned Pydantic schemas for deterministic data preparation."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from .selection_schemas import SourceSelectionBinding

MANIFEST_SCHEMA_VERSION = 4
PREPARATION_ALGORITHM_VERSION = "deterministic-png-split-v3"
DHASH_ALGORITHM = "pillow-dhash-9x8-l-v1"
NEAR_DUPLICATE_STRATEGY = "exact-dhash-bktree-v1"
MAX_NEAR_DUPLICATE_SOURCES = 100_000
MAX_NEAR_DUPLICATE_DISTANCE_EVALUATIONS = 50_000_000
TOOL_VERSION = "0.1.0a0"
PNG_COMPRESSION_LEVEL = 9
SplitName = Literal["train", "validation", "test"]
DuplicateContentKind = Literal["source_bytes", "prepared_rgb", "prepared_grayscale"]
NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Fingerprint = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]


def normalize_relative_posix_path(value: str) -> str:
    """Normalize and validate a portable source-relative POSIX path."""

    normalized = unicodedata.normalize("NFC", value.replace("\\", "/")).strip()
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or re.match(r"^[A-Za-z]:", normalized)
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Expected a normalized relative POSIX path, received {value!r}.")
    return path.as_posix()


class SourceMetadata(BaseModel):
    """Operator-supplied source provenance; no legal facts are inferred."""

    model_config = ConfigDict(extra="forbid")

    source_name: NonBlankString
    source_version: NonBlankString
    source_reference: NonBlankString
    license: NonBlankString
    license_reference: NonBlankString | None
    retrieval_date: date
    preprocessing_version: NonBlankString
    notes: str | None = None
    source_to_group_mapping: dict[str, NonBlankString] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_license_and_groups(self) -> Self:
        if self.license_reference is None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9.+-]*(?:\s+(?:AND|OR|WITH)\s+[A-Za-z0-9.+-]+)*",
            self.license,
        ):
            raise ValueError(
                "license_reference may be null only when license is supplied as a "
                "complete identifier."
            )

        normalized: dict[str, str] = {}
        casefolded: dict[str, str] = {}
        for raw_path, group_id in self.source_to_group_mapping.items():
            path = normalize_relative_posix_path(raw_path)
            folded = path.casefold()
            if folded in casefolded and casefolded[folded] != path:
                raise ValueError(
                    "source_to_group_mapping contains case-fold-colliding paths: "
                    f"{casefolded[folded]!r} and {path!r}."
                )
            if path in normalized:
                raise ValueError(f"Duplicate normalized group mapping path: {path!r}.")
            normalized[path] = group_id
            casefolded[folded] = path
        self.source_to_group_mapping = dict(sorted(normalized.items()))
        return self


class SplitRatios(BaseModel):
    """Requested split ratios stored without binary floating-point drift."""

    model_config = ConfigDict(extra="forbid")

    train: float = Field(ge=0.0, le=1.0)
    validation: float = Field(ge=0.0, le=1.0)
    test: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        if abs((self.train + self.validation + self.test) - 1.0) > 1e-9:
            raise ValueError("train, validation, and test ratios must sum to 1 within 1e-9.")
        if self.train == 0.0:
            raise ValueError("The train ratio must be greater than zero.")
        return self


class SplitCounts(BaseModel):
    """Actual image counts by split."""

    model_config = ConfigDict(extra="forbid")

    train: int = Field(ge=0)
    validation: int = Field(ge=0)
    test: int = Field(ge=0)


class PreparationConfiguration(BaseModel):
    """Deterministic encoding and fingerprint settings."""

    model_config = ConfigDict(extra="forbid")

    output_format: Literal["PNG"] = "PNG"
    png_compression_level: Literal[9] = 9
    png_optimize: Literal[False] = False
    grayscale_mode: Literal["L"] = "L"
    rgb_mode: Literal["RGB"] = "RGB"
    dhash_algorithm: Literal["pillow-dhash-9x8-l-v1"] = "pillow-dhash-9x8-l-v1"
    near_duplicate_threshold: int = Field(ge=0, le=16)


class ManifestEntry(BaseModel):
    """One authoritative source and its deterministic prepared pair."""

    model_config = ConfigDict(extra="forbid")

    source_id: NonBlankString
    group_id: NonBlankString | None
    source_relative_path: str
    source_sha256: Sha256
    prepared_rgb_sha256: Sha256
    prepared_grayscale_sha256: Sha256
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    split: SplitName
    rgb_output_path: str
    grayscale_output_path: str
    image_fingerprint: Fingerprint

    @field_validator(
        "source_relative_path",
        "rgb_output_path",
        "grayscale_output_path",
        mode="before",
    )
    @classmethod
    def validate_relative_paths(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Manifest paths must be strings.")
        normalized = normalize_relative_posix_path(value)
        if normalized != value:
            raise ValueError(f"Manifest path is not canonical POSIX form: {value!r}.")
        return normalized


class DuplicateRecord(BaseModel):
    """One exact-content set assigned as a single split unit."""

    model_config = ConfigDict(extra="forbid")

    content_sha256: Sha256
    source_ids: list[NonBlankString] = Field(min_length=2)
    group_id: NonBlankString | None
    split: SplitName
    content_kind: DuplicateContentKind


class DuplicateEvidence(BaseModel):
    """Exact duplicate sets separated by their authoritative content kind."""

    model_config = ConfigDict(extra="forbid")

    source_bytes: list[DuplicateRecord]
    prepared_rgb: list[DuplicateRecord]
    prepared_grayscale: list[DuplicateRecord]

    @model_validator(mode="after")
    def validate_content_kinds(self) -> Self:
        for content_kind in ("source_bytes", "prepared_rgb", "prepared_grayscale"):
            records = getattr(self, content_kind)
            if any(record.content_kind != content_kind for record in records):
                raise ValueError(
                    f"duplicate_evidence.{content_kind} contains a mismatched content_kind."
                )
        return self


class NearDuplicateRecord(BaseModel):
    """Review evidence for a deterministic dHash pair."""

    model_config = ConfigDict(extra="forbid")

    left_source_id: NonBlankString
    right_source_id: NonBlankString
    left_fingerprint: Fingerprint
    right_fingerprint: Fingerprint
    hamming_distance: int = Field(ge=0, le=64)
    left_split: SplitName
    right_split: SplitName


class NearDuplicateSummary(BaseModel):
    """Fingerprint configuration plus stable review pairs."""

    model_config = ConfigDict(extra="forbid")

    algorithm: Literal["pillow-dhash-9x8-l-v1"] = "pillow-dhash-9x8-l-v1"
    strategy: Literal["exact-dhash-bktree-v1"] = "exact-dhash-bktree-v1"
    threshold: int = Field(ge=0, le=16)
    source_count: int = Field(ge=1)
    index_node_count: int = Field(ge=1)
    distance_evaluations: int = Field(ge=0)
    source_limit: Literal[100000] = 100_000
    distance_evaluation_limit: Literal[50000000] = 50_000_000
    pairs: list[NearDuplicateRecord]


class SplitManifest(BaseModel):
    """Canonical evidence for one prepared split."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[4] = 4
    split: SplitName
    entries: list[ManifestEntry]


class RootManifest(BaseModel):
    """Canonical root evidence for a complete prepared dataset."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[4] = 4
    source_metadata: SourceMetadata
    source_selection: SourceSelectionBinding | None = None
    preparation_algorithm_version: Literal["deterministic-png-split-v3"] = (
        "deterministic-png-split-v3"
    )
    preparation_configuration: PreparationConfiguration
    seed: int = Field(ge=0)
    requested_ratios: SplitRatios
    actual_counts: SplitCounts
    source_count: int = Field(ge=1)
    group_count: int = Field(ge=0)
    duplicate_evidence: DuplicateEvidence
    near_duplicates: NearDuplicateSummary
    tool_version: Literal["0.1.0a0"] = "0.1.0a0"
    code_sha: GitSha | None
    split_manifests: dict[SplitName, str]
    canonical_split_hash: Sha256

    @field_validator("split_manifests")
    @classmethod
    def validate_split_manifest_paths(cls, value: dict[SplitName, str]) -> dict[SplitName, str]:
        required = {"train", "validation", "test"}
        if set(value) != required:
            raise ValueError("split_manifests must contain train, validation, and test.")
        normalized: dict[SplitName, str] = {}
        for split, path in value.items():
            candidate = normalize_relative_posix_path(path)
            if candidate != path:
                raise ValueError(f"Split manifest path is not canonical: {path!r}.")
            normalized[split] = candidate
        return normalized


class ValidationSummary(BaseModel):
    """Machine-readable independent validation result."""

    model_config = ConfigDict(extra="forbid")

    valid: Literal[True] = True
    schema_version: Literal[4] = 4
    preparation_algorithm_version: Literal["deterministic-png-split-v3"] = (
        "deterministic-png-split-v3"
    )
    canonical_split_hash: Sha256
    source_count: int = Field(ge=1)
    actual_counts: SplitCounts
    files_verified: int = Field(ge=1)
    source_verified: bool
    source_files_verified: int = Field(ge=0)
    selection_bound: bool = False
    selection_verified: bool = False
    assignment_verified: bool


__all__ = [
    "DHASH_ALGORITHM",
    "MANIFEST_SCHEMA_VERSION",
    "MAX_NEAR_DUPLICATE_DISTANCE_EVALUATIONS",
    "MAX_NEAR_DUPLICATE_SOURCES",
    "NEAR_DUPLICATE_STRATEGY",
    "PNG_COMPRESSION_LEVEL",
    "PREPARATION_ALGORITHM_VERSION",
    "TOOL_VERSION",
    "DuplicateContentKind",
    "DuplicateEvidence",
    "DuplicateRecord",
    "ManifestEntry",
    "NearDuplicateRecord",
    "NearDuplicateSummary",
    "PreparationConfiguration",
    "RootManifest",
    "SourceMetadata",
    "SplitCounts",
    "SplitManifest",
    "SplitName",
    "SplitRatios",
    "ValidationSummary",
    "normalize_relative_posix_path",
]
