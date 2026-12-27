"""Runtime, dependency, and honestly scoped memory evidence."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import numpy
import PIL
import torch
import torchvision

import image_colorizer

from .schemas import (
    CpuPeakMethod,
    DependencyRecord,
    ImportProvenance,
    RuntimeProvenance,
)


def _version(distribution: str, fallback: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return fallback


def _import_provenance(module_file: str | None) -> ImportProvenance:
    if module_file is None:
        return "unknown"
    normalized = Path(module_file).as_posix().casefold()
    if "site-packages" in normalized:
        return "site-packages"
    if normalized.endswith((".py", ".pyd")):
        return "source-checkout"
    return "unknown"


def runtime_provenance(device: torch.device) -> RuntimeProvenance:
    """Collect versioned dependencies without recording absolute module paths."""

    dependencies = [
        DependencyRecord(
            name="Python",
            version=platform.python_version(),
            import_provenance="stdlib",
        ),
        DependencyRecord(
            name="PyTorch",
            version=torch.__version__,
            import_provenance=_import_provenance(torch.__file__),
        ),
        DependencyRecord(
            name="TorchVision",
            version=torchvision.__version__,
            import_provenance=_import_provenance(torchvision.__file__),
        ),
        DependencyRecord(
            name="NumPy",
            version=numpy.__version__,
            import_provenance=_import_provenance(numpy.__file__),
        ),
        DependencyRecord(
            name="Pillow",
            version=PIL.__version__,
            import_provenance=_import_provenance(PIL.__file__),
        ),
        DependencyRecord(
            name="image-colorizer-baseline",
            version=_version("image-colorizer-baseline", "0.1.0a0"),
            import_provenance=_import_provenance(image_colorizer.__file__),
        ),
    ]
    name: str | None = None
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    return RuntimeProvenance(
        python_version=platform.python_version(),
        platform=platform.platform(),
        device_type=cast("Literal['cpu', 'cuda']", device.type),
        device_name=name,
        dependencies=dependencies,
    )


def cpu_process_peak_memory() -> tuple[int | None, CpuPeakMethod | None, str | None]:
    """Return a reliable platform-specific process peak or an explicit reason."""

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_: ClassVar[list[tuple[str, Any]]] = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle,
                ctypes.byref(counters),
                counters.cb,
            )
            if not ok:
                return None, None, "Windows GetProcessMemoryInfo returned failure."
            return (
                int(counters.PeakWorkingSetSize),
                "windows-getprocessmemoryinfo-peak-working-set-v1",
                None,
            )
        except (AttributeError, OSError, ValueError) as exc:
            return None, None, f"Windows process peak measurement unavailable: {exc}"

    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, OSError, ValueError) as exc:
        return None, None, f"resource.getrusage unavailable: {exc}"
    if sys.platform == "darwin":
        return peak, "resource-getrusage-ru_maxrss-bytes-v1", None
    return peak * 1024, "resource-getrusage-ru_maxrss-kib-v1", None


def current_validation_runtime(
    recorded: RuntimeProvenance,
) -> RuntimeProvenance:
    """Collect current provenance on the recorded device when executable."""

    if recorded.device_type == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return runtime_provenance(device)


def runtime_environment_matches(
    recorded: RuntimeProvenance,
    current: RuntimeProvenance,
) -> bool:
    """Compare the complete versioned runtime provenance contract."""

    return recorded == current


def reset_cuda_peak_memory(device: torch.device) -> None:
    """Reset CUDA peak statistics only when CUDA is the active device."""

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def cuda_peak_memory(
    device: torch.device,
) -> tuple[int | None, int | None, str | None]:
    """Return CUDA allocated/reserved peaks or an explicit unavailable reason."""

    if device.type != "cuda":
        return None, None, "CUDA was not the active experiment device."
    return (
        int(torch.cuda.max_memory_allocated(device)),
        int(torch.cuda.max_memory_reserved(device)),
        None,
    )


__all__ = [
    "cpu_process_peak_memory",
    "cuda_peak_memory",
    "current_validation_runtime",
    "reset_cuda_peak_memory",
    "runtime_environment_matches",
    "runtime_provenance",
]
