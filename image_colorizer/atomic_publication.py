"""Owned staging and atomic no-replace directory publication helpers."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class OwnedStaging:
    """One marker-owned sibling staging directory."""

    path: Path
    owner_token: str
    marker_name: str
    prefix: str

    @property
    def marker_path(self) -> Path:
        return self.path / self.marker_name


def output_path_lexists(path: Path) -> bool:
    """Return true for files, directories, junctions, and broken symlinks."""

    return os.path.lexists(os.fspath(path))


def create_owned_staging(
    output_root: Path,
    *,
    prefix: str,
    marker_name: str,
) -> OwnedStaging:
    """Create and mark a unique same-filesystem sibling staging directory."""

    if not prefix.startswith(".") or not prefix.endswith("-"):
        raise ValueError("Owned staging prefix must be hidden and end with '-'.")
    if "/" in marker_name or "\\" in marker_name or not marker_name.startswith("."):
        raise ValueError("Owned staging marker must be one hidden filename.")
    output_parent = output_root.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=output_parent))
    staging = OwnedStaging(
        path=path,
        owner_token=token,
        marker_name=marker_name,
        prefix=prefix,
    )
    staging.marker_path.write_text(
        json.dumps({"owner_token": token}),
        encoding="utf-8",
    )
    return staging


def cleanup_owned_staging(staging: OwnedStaging, output_parent: Path) -> None:
    """Remove only a staging directory whose marker and location prove ownership."""

    try:
        marker_payload = json.loads(staging.marker_path.read_text(encoding="utf-8"))
        resolved_staging = staging.path.resolve()
        if (
            marker_payload != {"owner_token": staging.owner_token}
            or resolved_staging.parent != output_parent.resolve()
            or not staging.path.name.startswith(staging.prefix)
        ):
            return
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return
    shutil.rmtree(staging.path)


def publish_staging_no_replace(staging: Path, output_root: Path) -> None:
    """Atomically rename staging while refusing every existing destination."""

    if os.name == "nt":
        os.rename(staging, output_root)
        return

    import ctypes

    source = os.fsencode(staging)
    destination = os.fsencode(output_root)
    result: int
    if sys.platform.startswith("linux"):
        at_fdcwd = -100
        rename_noreplace = 1
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        result = renameat2(
            at_fdcwd,
            source,
            at_fdcwd,
            destination,
            rename_noreplace,
        )
    elif sys.platform == "darwin":
        rename_excl = 0x00000004
        libc = ctypes.CDLL(None, use_errno=True)
        renamex_np = libc.renamex_np
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        result = renamex_np(source, destination, rename_excl)
    else:
        raise OSError(
            "This platform does not provide a supported atomic no-replace directory rename."
        )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(
            error_number,
            os.strerror(error_number),
            os.fspath(output_root),
        )


__all__ = [
    "OwnedStaging",
    "cleanup_owned_staging",
    "create_owned_staging",
    "output_path_lexists",
    "publish_staging_no_replace",
]
