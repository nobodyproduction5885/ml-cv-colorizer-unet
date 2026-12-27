"""Tests for the typed configuration loader."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import pytest

pytest.importorskip("pydantic")

from image_colorizer.configuration import (
    DEFAULT_CONFIG_RESOURCE,
    ENV_PREFIX,
    AppConfig,
    ConfigError,
    RuntimeConfig,
    load_app_config,
)


@pytest.fixture()
def sample_config_dict() -> dict:
    return {
        "directories": {
            "data": {
                "train": "./data/train",
                "val": "./data/val",
                "test": "./data/test",
                "play_data": "./data/play_data",
                "play_data_output": "./data/play_data/output",
                "stage_data": "./data/stage_data",
            },
            "models": "./models",
            "config": "./config",
            "tests": "./tests",
        },
        "model": {
            "name": "GrayToColorUNet",
            "architecture": "unet.py",
            "path": "./models",
            "file_name": "model.pth",
        },
        "training": {
            "epochs": 10,
            "batch_size": 4,
            "accumulation_steps": 1,
            "num_workers": 0,
            "pin_memory": False,
            "shuffle": True,
            "early_stopping": True,
            "early_stopping_patience": 5,
            "step_decrease_interval": 5,
            "img_height": 32,
            "img_width": 32,
            "augmentations": ["horizontal_flip"],
            "mixed_precision": False,
        },
        "optimizer": {
            "type": "adam",
            "params": {
                "lr": 0.001,
                "weight_decay": 0.0,
            },
        },
        "scheduler": {
            "type": "ReduceLROnPlateau",
            "params": {
                "mode": "max",
                "factor": 0.5,
                "patience": 2,
            },
        },
        "metrics": {
            "psnr": {
                "enabled": True,
                "max_pixel": 1.0,
                "eps": 1e-10,
                "reduction": "mean",
            }
        },
        "runtime": {
            "seed": 42,
            "deterministic_algorithms": True,
            "cudnn_benchmark": False,
            "preferred_device": "cpu",
            "logging": {"level": "DEBUG", "timestamp_format": "%H:%M:%S"},
        },
    }


@pytest.fixture()
def config_file(tmp_path: Path, sample_config_dict: dict) -> Path:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(sample_config_dict), encoding="utf-8")
    return config_path


def test_load_app_config_returns_typed_model(config_file: Path) -> None:
    config = load_app_config(config_path=config_file, environ={})
    assert isinstance(config, AppConfig)
    assert config.training.epochs == 10
    assert config.directories.data.train == Path("./data/train")
    assert isinstance(config.runtime, RuntimeConfig)
    assert config.runtime.logging.level == "DEBUG"


def test_packaged_default_config_loads_outside_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    config = load_app_config(environ={})

    assert config.model.name == "GrayToColorUNet"
    assert config.output_contract.model_output_range == "[0, 1]"
    assert files("image_colorizer").joinpath(DEFAULT_CONFIG_RESOURCE).is_file()


def test_packaged_default_matches_repository_configuration() -> None:
    repository_config = json.loads(
        (Path(__file__).parents[1] / "config" / "config.json").read_text(encoding="utf-8")
    )
    with (
        files("image_colorizer")
        .joinpath(DEFAULT_CONFIG_RESOURCE)
        .open(
            "r",
            encoding="utf-8",
        ) as packaged_file
    ):
        packaged_config = json.load(packaged_file)

    assert packaged_config == repository_config


def test_environment_override(monkeypatch: pytest.MonkeyPatch, config_file: Path) -> None:
    env_key = f"{ENV_PREFIX}TRAINING__EPOCHS"
    monkeypatch.setenv(env_key, "20")

    config = load_app_config(config_path=config_file)
    assert config.training.epochs == 20


def test_env_file_overrides(config_file: Path, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{ENV_PREFIX}OPTIMIZER__PARAMS__LR=0.01\n", encoding="utf-8")

    config = load_app_config(config_path=config_file, env_file=env_file, environ={})
    assert config.optimizer.params.lr == 0.01


def test_runtime_environment_override(config_file: Path) -> None:
    config = load_app_config(
        config_path=config_file,
        environ={f"{ENV_PREFIX}RUNTIME__LOGGING__LEVEL": "ERROR"},
    )
    assert config.runtime.logging.level == "ERROR"


def test_environment_override_with_list_index(config_file: Path) -> None:
    config = load_app_config(
        config_path=config_file,
        environ={
            f"{ENV_PREFIX}TRAINING__AUGMENTATIONS__0": "horizontal_flip",
            f"{ENV_PREFIX}TRAINING__AUGMENTATIONS__1": "gaussian_blur",
        },
    )

    assert config.training.augmentations == ["horizontal_flip", "gaussian_blur"]


def test_environment_override_invalid_list_path_raises(config_file: Path) -> None:
    with pytest.raises(ConfigError):
        load_app_config(
            config_path=config_file,
            environ={f"{ENV_PREFIX}TRAINING__EPOCHS__0": "invalid"},
        )


def test_missing_file_raises_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_app_config(config_path=tmp_path / "missing.json")


def test_validation_error_surfaces(sample_config_dict: dict, config_file: Path) -> None:
    broken = sample_config_dict.copy()
    broken["training"] = broken["training"].copy()
    broken["training"]["epochs"] = -1
    config_file.write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(ConfigError):
        load_app_config(config_path=config_file, environ={})


def test_default_runtime_section_when_missing(sample_config_dict: dict, config_file: Path) -> None:
    stripped = sample_config_dict.copy()
    stripped.pop("runtime")
    config_file.write_text(json.dumps(stripped), encoding="utf-8")

    config = load_app_config(config_path=config_file, environ={})
    assert isinstance(config.runtime, RuntimeConfig)
    assert config.runtime.logging.level == "INFO"
