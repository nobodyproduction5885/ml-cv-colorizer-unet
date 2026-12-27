"""Tests for runtime initialization helpers."""

from __future__ import annotations

import logging
from unittest import mock

import pytest
import torch

runtime_module = pytest.importorskip("image_colorizer.runtime")
configuration_module = pytest.importorskip("image_colorizer.configuration")

LoggingConfig = configuration_module.LoggingConfig
RuntimeConfig = configuration_module.RuntimeConfig
initialize_runtime = runtime_module.initialize_runtime
select_device = runtime_module.select_device


def test_select_device_auto_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device = select_device("auto")
    assert device.type == "cpu"


def test_initialize_runtime_configures_logging_and_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spy = mock.Mock()
    monkeypatch.setattr(torch, "manual_seed", spy)

    runtime_config = RuntimeConfig(
        seed=7,
        deterministic_algorithms=False,
        cudnn_benchmark=True,
        preferred_device="cpu",
        logging=LoggingConfig(level="DEBUG"),
    )

    device = initialize_runtime(runtime_config)

    assert device.type == "cpu"
    spy.assert_called_once_with(7)
    assert logging.getLogger().level == logging.DEBUG
