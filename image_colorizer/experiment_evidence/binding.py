"""Canonical construction and comparison of prepared-dataset evidence."""

from __future__ import annotations

from typing import Literal

from image_colorizer.data_preparation.canonical import sha256_bytes
from image_colorizer.data_preparation.legacy_v3 import LegacyRootManifestV3
from image_colorizer.data_preparation.schemas import RootManifest

from .schemas import (
    PreparedDatasetBinding,
    SourceMetadataIdentity,
)

PreparedAssurance = Literal["prepared-only", "source-bound"]


def build_prepared_dataset_binding(
    manifest: RootManifest | LegacyRootManifestV3,
    manifest_bytes: bytes,
    assurance_level: PreparedAssurance,
) -> PreparedDatasetBinding:
    """Derive every repeated prepared-dataset claim from authoritative evidence."""

    root_hash = sha256_bytes(manifest_bytes)
    metadata = manifest.source_metadata
    return PreparedDatasetBinding(
        manifest_schema_version=manifest.schema_version,
        preparation_algorithm_version=manifest.preparation_algorithm_version,
        root_manifest_sha256=root_hash,
        canonical_split_hash=manifest.canonical_split_hash,
        dataset_identifier=f"prepared-manifest-sha256:{root_hash}",
        split_identifier=f"sha256:{manifest.canonical_split_hash}",
        source_metadata=SourceMetadataIdentity(
            source_name=metadata.source_name,
            source_version=metadata.source_version,
            source_reference=metadata.source_reference,
            license=metadata.license,
            license_reference=metadata.license_reference,
            retrieval_date=metadata.retrieval_date.isoformat(),
            preprocessing_version=metadata.preprocessing_version,
        ),
        counts=manifest.actual_counts,
        assurance_level=assurance_level,
    )


def prepared_bindings_match_except_assurance(
    recorded: PreparedDatasetBinding,
    reconstructed: PreparedDatasetBinding,
) -> bool:
    """Compare every canonical binding field except the current assurance level."""

    return recorded.model_dump(
        mode="json",
        exclude={"assurance_level"},
    ) == reconstructed.model_dump(
        mode="json",
        exclude={"assurance_level"},
    )


__all__ = [
    "PreparedAssurance",
    "build_prepared_dataset_binding",
    "prepared_bindings_match_except_assurance",
]
