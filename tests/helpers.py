"""Shared builders for deterministic real-model tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from image_colorizer.configuration import AppConfig


def build_config(
    tmp_path: Path,
    *,
    data_root: Path,
    model_directory: Path | None = None,
    epochs: int = 2,
    accumulation_steps: int = 1,
    batch_size: int = 2,
    shuffle: bool = False,
    optimizer_type: Literal["adam", "sgd"] = "sgd",
    scheduler_type: Literal["StepLR", "ReduceLROnPlateau"] = "StepLR",
    l1_weight: float = 1.0,
    mse_weight: float = 1.0,
    augmentations: list[str] | None = None,
    img_height: int = 8,
    img_width: int = 8,
    num_workers: int = 0,
    mixed_precision: bool = False,
) -> AppConfig:
    model_directory = model_directory or (tmp_path / "models")
    payload: dict[str, Any] = {
        "directories": {
            "data": {
                "train": str(data_root / "train"),
                "val": str(data_root / "val"),
                "test": str(data_root / "test"),
                "play_data": str(tmp_path / "play"),
                "play_data_output": str(tmp_path / "play" / "output"),
                "stage_data": str(tmp_path / "stage"),
            },
            "models": str(model_directory),
            "config": str(tmp_path / "config"),
            "tests": str(tmp_path / "tests"),
        },
        "model": {
            "name": "GrayToColorUNet",
            "architecture": "model_parts/unet.py",
            "path": str(model_directory),
            "file_name": "synthetic_baseline.pt",
            "in_channels": 1,
            "out_channels": 3,
            "base_features": 2,
        },
        "output_contract": {
            "target_representation": "RGB",
            "input_range": "[0, 1]",
            "target_range": "[0, 1]",
            "model_output_range": "[0, 1]",
            "output_activation": "sigmoid",
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "accumulation_steps": accumulation_steps,
            "num_workers": num_workers,
            "pin_memory": False,
            "shuffle": shuffle,
            "early_stopping": False,
            "early_stopping_patience": 2,
            "step_decrease_interval": 1,
            "img_height": img_height,
            "img_width": img_width,
            "augmentations": augmentations or [],
            "mixed_precision": mixed_precision,
        },
        "loss": {"l1_weight": l1_weight, "mse_weight": mse_weight},
        "optimizer": {
            "type": optimizer_type,
            "params": {"lr": 0.01, "weight_decay": 0.0},
        },
        "scheduler": (
            {
                "type": "StepLR",
                "params": {"step_size": 1, "gamma": 0.8},
            }
            if scheduler_type == "StepLR"
            else {
                "type": "ReduceLROnPlateau",
                "params": {"mode": "min", "factor": 0.5, "patience": 2},
            }
        ),
        "metrics": {
            "psnr": {
                "enabled": True,
                "max_pixel": 1.0,
                "eps": 1e-10,
                "reduction": "mean",
            },
            "ssim": {
                "enabled": True,
                "data_range": 1.0,
                "window_size": 7,
                "sigma": 1.5,
            },
        },
        "dataset": {
            "identifier": "synthetic-fixture-v1",
            "split_identifier": "tracked-identities-v1",
        },
        "runtime": {
            "seed": 123,
            "deterministic_algorithms": True,
            "cudnn_benchmark": False,
            "preferred_device": "cpu",
            "logging": {
                "level": "INFO",
                "timestamp_format": "%Y-%m-%d %H:%M:%S",
            },
        },
    }
    return AppConfig.model_validate(payload)


__all__ = ["build_config"]
