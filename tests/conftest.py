"""Pytest fixtures for the deterministic synthetic colorization dataset."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.synthetic import generate_dataset


@pytest.fixture()
def synthetic_data(tmp_path: Path) -> Path:
    root = tmp_path / "synthetic"
    generate_dataset(root)
    return root
