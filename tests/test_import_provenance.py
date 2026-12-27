"""Scientific dependencies must resolve outside the repository checkout."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy
import PIL
import torch
import torchvision


def _resolved_module_path(module: ModuleType) -> Path:
    raw_path = getattr(module, "__file__", None)
    assert raw_path is not None, f"{module.__name__} does not expose a module path"
    return Path(raw_path).resolve()


def test_scientific_imports_resolve_outside_repository() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    for module in (torch, torchvision, numpy, PIL):
        module_path = _resolved_module_path(module)
        assert module_path.is_file()
        assert not module_path.is_relative_to(
            repository_root
        ), f"{module.__name__} resolved inside repository root: {module_path}"
