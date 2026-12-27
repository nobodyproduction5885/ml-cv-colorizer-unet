"""Canonical schemas for authoritative local color-target selection."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

SELECTION_SCHEMA_VERSION = 1
SELECTION_ALGORITHM_VERSION = "authoritative-color-target-selection-v1"
CHROMA_SUITABILITY_VERSION = "rgb-chroma-suitability-v1"
PAIR_AUDIT_VERSION = "legacy-colorization-pair-audit-v1"
GRAYSCALE_AGREEMENT_MAE_LIMIT = 6.0
CHROMA_PIXEL_DIFFERENCE_THRESHOLD = 8
LOW_CHROMA_SCORE_THRESHOLD = 0.01
LOW_CHROMA_PIXEL_PERCENT_THRESHOLD = 5.0

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PairStatus = Literal[
    "VALID_PAIR",
    "ORPHAN_BEFORE",
    "ORPHAN_AFTER",
    "AMBIGUOUS_PAIR",
    "DIMENSION_MISMATCH",
    "BEFORE_NOT_GRAYSCALE",
    "AFTER_NOT_COLOR_TARGET",
    "GRAYSCALE_MISMATCH",
    "CORRUPT_SOURCE",
]
PairResolution = Literal["EXCLUDE_INVALID_PAIR", "ACCEPT_AFTER_AS_COLOR_TARGET"]
SuitabilityClassification = Literal[
    "COLOR_TARGET",
    "LOW_CHROMA_TARGET",
    "EXACT_GRAYSCALE_TARGET",
]
SelectionReason = Literal[
    "LEGACY_BEFORE_INPUT",
    "INVALID_PAIRED_AFTER",
    "ORPHAN_ROLE_FILE",
    "AMBIGUOUS_PAIR_IDENTITY",
    "EXACT_GRAYSCALE_TARGET",
    "CORRUPT_OR_UNREADABLE",
    "REVIEWED_EXCLUSION",
]


class ChromaSuitability(BaseModel):
    """Deterministic integer-derived target-suitability evidence."""

    model_config = ConfigDict(extra="forbid")

    policy_version: Literal["rgb-chroma-suitability-v1"] = "rgb-chroma-suitability-v1"
    exact_grayscale: bool
    mean_abs_r_minus_g: float = Field(ge=0.0, le=255.0)
    mean_abs_r_minus_b: float = Field(ge=0.0, le=255.0)
    mean_abs_g_minus_b: float = Field(ge=0.0, le=255.0)
    normalized_chroma_score: float = Field(ge=0.0, le=1.0)
    channel_difference_threshold: Literal[8] = 8
    pixels_exceeding_threshold_percent: float = Field(ge=0.0, le=100.0)
    classification: SuitabilityClassification


class SelectionFileEvidence(BaseModel):
    """Immutable evidence for every file under the selected source root."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    source_sha256: Sha256
    supported_image: bool
    decoded: bool
    image_format: str | None = None
    source_mode: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    decoded_rgb_sha256: Sha256 | None = None
    prepared_grayscale_sha256: Sha256 | None = None
    chroma: ChromaSuitability | None = None
    decode_error: str | None = None

    @model_validator(mode="after")
    def validate_decoding_evidence(self) -> SelectionFileEvidence:
        decoded_fields = (
            self.image_format,
            self.source_mode,
            self.width,
            self.height,
            self.decoded_rgb_sha256,
            self.prepared_grayscale_sha256,
            self.chroma,
        )
        if self.decoded:
            if not self.supported_image or any(value is None for value in decoded_fields):
                raise ValueError("Decoded file evidence must contain complete image evidence.")
            if self.decode_error is not None:
                raise ValueError("Decoded file evidence cannot contain decode_error.")
        elif any(value is not None for value in decoded_fields):
            raise ValueError("Undecoded file evidence cannot contain decoded image fields.")
        return self


class PairAuditRecord(BaseModel):
    """One deterministic legacy-role identity and its audit outcome."""

    model_config = ConfigDict(extra="forbid")

    pair_id: Sha256
    identity_key: NonBlankString
    before_relative_paths: list[str]
    after_relative_paths: list[str]
    before_dimensions: tuple[int, int] | None = None
    after_dimensions: tuple[int, int] | None = None
    before_mode: str | None = None
    after_mode: str | None = None
    before_source_sha256: Sha256 | None = None
    after_source_sha256: Sha256 | None = None
    before_decoded_rgb_sha256: Sha256 | None = None
    after_decoded_rgb_sha256: Sha256 | None = None
    before_exact_grayscale: bool | None = None
    after_has_measurable_chroma: bool | None = None
    grayscale_agreement_mae: float | None = Field(default=None, ge=0.0, le=255.0)
    grayscale_agreement_limit: float = Field(
        default=GRAYSCALE_AGREEMENT_MAE_LIMIT,
        ge=GRAYSCALE_AGREEMENT_MAE_LIMIT,
        le=GRAYSCALE_AGREEMENT_MAE_LIMIT,
    )
    grayscale_agrees: bool | None = None
    status: PairStatus
    reviewed_resolution: PairResolution | None = None


class PairAuditSummary(BaseModel):
    """Stable counts for all recognized source-pair outcomes."""

    model_config = ConfigDict(extra="forbid")

    before_role_count: int = Field(ge=0)
    after_role_count: int = Field(ge=0)
    valid_pair_count: int = Field(ge=0)
    orphan_before_count: int = Field(ge=0)
    orphan_after_count: int = Field(ge=0)
    ambiguous_pair_count: int = Field(ge=0)
    dimension_mismatch_count: int = Field(ge=0)
    before_not_grayscale_count: int = Field(ge=0)
    after_not_color_target_count: int = Field(ge=0)
    grayscale_mismatch_count: int = Field(ge=0)
    corrupt_pair_count: int = Field(ge=0)
    reviewed_resolution_count: int = Field(ge=0)
    unresolved_invalid_pair_count: int = Field(ge=0)


class ExcludedSelectionFile(BaseModel):
    """One source file excluded from authoritative-target preparation."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    reason: SelectionReason
    pair_id: Sha256 | None = None


class SourceSelectionManifest(BaseModel):
    """Canonical complete-source audit and selected authoritative target set."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    algorithm_version: Literal["authoritative-color-target-selection-v1"] = (
        "authoritative-color-target-selection-v1"
    )
    pair_audit_version: Literal["legacy-colorization-pair-audit-v1"] = (
        "legacy-colorization-pair-audit-v1"
    )
    chroma_suitability_version: Literal["rgb-chroma-suitability-v1"] = "rgb-chroma-suitability-v1"
    original_source_root_identity: Sha256
    file_evidence: list[SelectionFileEvidence]
    pair_records: list[PairAuditRecord]
    pair_audit_summary: PairAuditSummary
    selected_normalized_paths: list[str]
    excluded_files: list[ExcludedSelectionFile]
    selected_to_group_mapping: dict[str, NonBlankString] = Field(default_factory=dict)
    reviewed_include_paths: list[str] = Field(default_factory=list)
    reviewed_exclude_paths: list[str] = Field(default_factory=list)
    reviewed_pair_resolutions: dict[Sha256, PairResolution] = Field(default_factory=dict)
    reviewed_group_mapping: dict[str, NonBlankString] = Field(default_factory=dict)
    selected_file_count: int = Field(ge=1)
    excluded_file_count: int = Field(ge=0)
    exact_grayscale_selected_count: int = Field(ge=0)
    reviewed_exact_grayscale_selected_count: int = Field(ge=0)
    low_chroma_selected_count: int = Field(ge=0)
    color_target_selected_count: int = Field(ge=0)
    selected_set_hash: Sha256


class SourceSelectionBinding(BaseModel):
    """Path-free binding persisted in prepared schema-4 evidence."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    algorithm_version: Literal["authoritative-color-target-selection-v1"] = (
        "authoritative-color-target-selection-v1"
    )
    chroma_suitability_version: Literal["rgb-chroma-suitability-v1"] = "rgb-chroma-suitability-v1"
    selection_manifest_sha256: Sha256
    original_source_root_identity: Sha256
    selected_set_hash: Sha256
    selected_file_count: int = Field(ge=1)
    excluded_file_count: int = Field(ge=0)
    pair_audit_summary: PairAuditSummary


__all__ = [
    "CHROMA_PIXEL_DIFFERENCE_THRESHOLD",
    "CHROMA_SUITABILITY_VERSION",
    "GRAYSCALE_AGREEMENT_MAE_LIMIT",
    "LOW_CHROMA_PIXEL_PERCENT_THRESHOLD",
    "LOW_CHROMA_SCORE_THRESHOLD",
    "PAIR_AUDIT_VERSION",
    "SELECTION_ALGORITHM_VERSION",
    "SELECTION_SCHEMA_VERSION",
    "ChromaSuitability",
    "ExcludedSelectionFile",
    "PairAuditRecord",
    "PairAuditSummary",
    "PairResolution",
    "PairStatus",
    "SelectionFileEvidence",
    "SelectionReason",
    "SourceSelectionBinding",
    "SourceSelectionManifest",
    "SuitabilityClassification",
]
