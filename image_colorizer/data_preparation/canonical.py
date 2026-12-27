"""Canonical JSON and hashing helpers for prepared-dataset evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def _json_compatible(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize canonical UTF-8 JSON with a single trailing newline."""

    serialized = json.dumps(
        _json_compatible(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return f"{serialized}\n".encode()


def write_canonical_json(path: Path, value: Any) -> None:
    """Write canonical JSON after creating its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def sha256_bytes(content: bytes) -> str:
    """Return a lowercase SHA-256 hexadecimal digest."""

    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash a file without relying on platform-specific metadata."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_split_hash(root_manifest: BaseModel, entries: Sequence[BaseModel]) -> str:
    """Hash the canonical semantic identity of a prepared split collection."""

    root_identity = root_manifest.model_dump(
        mode="json",
        exclude={"canonical_split_hash", "split_manifests"},
    )
    ordered_entries = sorted(
        (entry.model_dump(mode="json") for entry in entries),
        key=lambda item: item["source_id"],
    )
    return sha256_bytes(
        canonical_json_bytes(
            {
                "root": root_identity,
                "entries": ordered_entries,
            }
        )
    )


__all__ = [
    "canonical_json_bytes",
    "canonical_split_hash",
    "sha256_bytes",
    "sha256_file",
    "write_canonical_json",
]
