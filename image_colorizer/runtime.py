"""Runtime initialization helpers for Image Colorizer."""

from __future__ import annotations

import logging
import random
from contextlib import suppress
from typing import Literal

import torch

try:  # pragma: no cover - optional dependency
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - executed in environments without numpy
    np = None  # type: ignore[assignment]

from .configuration import LoggingConfig, RuntimeConfig

LOG = logging.getLogger(__name__)

_LOG_LEVELS: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}


def configure_logging(config: LoggingConfig) -> None:
    """Configure root logging handlers if none are defined."""

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt=config.timestamp_format,
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    level = _LOG_LEVELS.get(config.level.upper())
    if level is None:  # pragma: no cover - guarded by validation
        level = logging.INFO
    root_logger.setLevel(level)
    LOG.debug("Logging configured", extra={"level": config.level})


def seed_everything(seed: int | None) -> None:
    """Seed Python, NumPy (if present), and PyTorch RNGs."""

    if seed is None:
        LOG.debug("Seed not provided; skipping RNG seeding.")
        return

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if np is not None:  # pragma: no branch - runtime check
        np.random.seed(seed)

    LOG.info("Runtime seed applied", extra={"seed": seed})


def configure_torch(runtime_config: RuntimeConfig) -> None:
    """Adjust PyTorch backend flags for determinism/performance."""

    torch.backends.cudnn.benchmark = runtime_config.cudnn_benchmark
    if runtime_config.deterministic_algorithms:
        with suppress(RuntimeError):
            torch.use_deterministic_algorithms(True)
    LOG.debug(
        "Torch backend configured",
        extra={
            "cudnn_benchmark": runtime_config.cudnn_benchmark,
            "deterministic": runtime_config.deterministic_algorithms,
        },
    )


def select_device(preferred: Literal["auto", "cpu", "cuda"]) -> torch.device:
    """Resolve the torch device that should be used for training."""

    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no GPU is available.")
        return torch.device("cuda")

    # Auto mode prefers CUDA if available, otherwise CPU.
    if torch.cuda.is_available():
        LOG.info("CUDA available; selecting GPU device")
        return torch.device("cuda")

    LOG.info("CUDA not available; falling back to CPU")
    return torch.device("cpu")


def initialize_runtime(runtime_config: RuntimeConfig) -> torch.device:
    """Fully configure logging, seeds, and device selection."""

    configure_logging(runtime_config.logging)
    seed_everything(runtime_config.seed)
    configure_torch(runtime_config)
    device = select_device(runtime_config.preferred_device)
    LOG.info("Runtime initialized", extra={"device": str(device)})
    return device


__all__ = [
    "configure_logging",
    "configure_torch",
    "initialize_runtime",
    "seed_everything",
    "select_device",
]
