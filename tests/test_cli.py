"""Typer CLI tests, including real checkpoint-backed PNG inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from image_colorizer.cli import app
from image_colorizer.inference import run_inference
from image_colorizer.training import (
    TrainingHistory,
    build_model,
    create_checkpoint,
    save_checkpoint,
    setup_optimizer_scheduler,
)
from tests.helpers import build_config

runner = CliRunner()


def _write_checkpoint(tmp_path: Path, synthetic_data: Path) -> Path:
    config = build_config(tmp_path, data_root=synthetic_data, epochs=1)
    model = build_model(config)
    optimizer, scheduler = setup_optimizer_scheduler(model, config)
    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        completed_epoch=0,
        global_optimizer_step=0,
        best_metric=1.0,
        best_metric_epoch=0,
        best_val_psnr=0.0,
        epochs_since_improvement=0,
        history=TrainingHistory(),
        config=config,
        train_loader_generator=torch.Generator().manual_seed(123),
    )
    path = tmp_path / "cli_checkpoint.pt"
    save_checkpoint(checkpoint, path)
    return path


def test_show_config_outputs_contract(
    tmp_path: Path,
    synthetic_data: Path,
    monkeypatch,
) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    monkeypatch.setattr("image_colorizer.cli.load_app_config", lambda **_: config)

    result = runner.invoke(app, ["show-config"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["model"]["name"] == "GrayToColorUNet"
    assert payload["output_contract"]["model_output_range"] == "[0, 1]"


def test_info_reports_parameter_count_and_provenance(
    tmp_path: Path,
    synthetic_data: Path,
    monkeypatch,
) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    monkeypatch.setattr("image_colorizer.cli.load_app_config", lambda **_: config)

    result = runner.invoke(app, ["info"])

    assert result.exit_code == 0
    assert "Model parameters:" in result.stdout
    assert "Output contract: RGB target [0, 1]" in result.stdout
    assert "torch: 2.9.0" in result.stdout


def test_infer_command_writes_reopenable_rgb_png(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    checkpoint = _write_checkpoint(tmp_path, synthetic_data)
    source = sorted((synthetic_data / "test").glob("*_after.png"))[0]
    output_directory = tmp_path / "cli_output"

    result = runner.invoke(
        app,
        [
            "infer",
            "--checkpoint",
            str(checkpoint),
            "--input",
            str(source),
            "--output",
            str(output_directory),
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.stdout
    summary = json.loads(result.stdout)
    assert summary["processed"] == 1
    output = Path(summary["outputs"][0])
    with Image.open(output) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"


def test_infer_command_returns_nonzero_for_invalid_checkpoint(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    source = sorted((synthetic_data / "test").glob("*_after.png"))[0]
    result = runner.invoke(
        app,
        [
            "infer",
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--input",
            str(source),
            "--output",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code != 0


def test_inference_refuses_to_overwrite_input(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    checkpoint = _write_checkpoint(tmp_path, synthetic_data)
    source = sorted((synthetic_data / "test").glob("*_after.png"))[0]

    with pytest.raises(ValueError, match="Refusing to overwrite inference input"):
        run_inference(
            checkpoint_path=checkpoint,
            input_path=source,
            output_directory=source.parent,
            device=torch.device("cpu"),
        )
