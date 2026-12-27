"""Typer CLI for the pre-alpha colorization research baseline."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, cast

import numpy
import PIL
import torch
import torchvision
import typer

from dataset import PairedImageDataset
from image_colorizer.data_preparation import (
    DataPreparationError,
    prepare_dataset,
    validate_prepared_dataset,
)
from image_colorizer.data_preparation.preparation import load_source_metadata
from image_colorizer.data_preparation.source_selection import (
    SourceSelectionError,
    load_source_selection,
)
from image_colorizer.data_preparation.validation import DataValidationError
from image_colorizer.experiment_evidence import (
    ExperimentEvidenceError,
    ExperimentValidationError,
    run_experiment_bundle,
    validate_experiment_bundle,
)
from image_colorizer.inference import inference_summary_dict, run_inference
from model_parts.unet import count_trainable_parameters

from .configuration import AppConfig, ConfigError, load_app_config
from .runtime import initialize_runtime, select_device
from .training import (
    CheckpointError,
    EvaluationResult,
    TrainingSummary,
    build_model,
    evaluate_model,
    train_model,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Prepare data, train, evaluate, inspect, and run the pre-alpha "
        "RGB colorization baseline."
    ),
)


def _load_config(
    config_path: Path | None,
    env_file: Path | None,
    environ: Mapping[str, str] | None,
) -> AppConfig:
    try:
        return load_app_config(config_path=config_path, env_file=env_file, environ=environ)
    except ConfigError as exc:
        typer.secho(f"Configuration error: {exc}", fg="red", err=True)
        raise typer.Exit(code=1) from exc


def _echo_training_summary(summary: TrainingSummary) -> None:
    typer.secho(f"Epochs completed: {summary.epochs_completed}", fg="cyan")
    typer.secho(
        f"Best validation loss: {summary.best_val_loss:.6f} "
        f"(epoch {summary.best_metric_epoch})",
        fg="green",
    )
    typer.secho(f"Best checkpoint: {summary.best_checkpoint}", fg="green")
    typer.secho(
        "Test metrics: "
        f"loss={summary.test_loss:.6f}, PSNR={summary.test_psnr:.6f}, "
        f"SSIM={summary.test_ssim:.6f}, samples={summary.test_sample_count}",
        fg="bright_blue",
    )


def _echo_evaluation(result: EvaluationResult, checkpoint: Path | None) -> None:
    location = str(checkpoint) if checkpoint else "configured best checkpoint"
    typer.secho(
        f"Evaluation from {location}: loss={result.loss:.6f}, "
        f"PSNR={result.psnr:.6f}, SSIM={result.ssim:.6f}, "
        f"samples={result.sample_count}",
        fg="green",
    )


def _count_pairs(directory: Path) -> tuple[int | None, str | None]:
    try:
        dataset = PairedImageDataset(directory)
    except (FileNotFoundError, ValueError) as exc:
        return None, str(exc)
    return len(dataset), None


def run_train(
    *,
    config_path: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    resume: bool = True,
    plot: bool = True,
) -> TrainingSummary:
    config = _load_config(config_path, env_file, environ)
    device = initialize_runtime(config.runtime)
    summary = train_model(config, device, resume=resume, plot=plot)
    _echo_training_summary(summary)
    return summary


def run_evaluate(
    *,
    config_path: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    checkpoint: Path | None = None,
) -> EvaluationResult:
    config = _load_config(config_path, env_file, environ)
    device = initialize_runtime(config.runtime)
    try:
        result = evaluate_model(config, device, checkpoint=checkpoint)
    except (FileNotFoundError, CheckpointError, ValueError) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(code=1) from exc
    _echo_evaluation(result, checkpoint)
    return result


@app.command()
def train(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
    no_resume: Annotated[bool, typer.Option("--no-resume")] = False,
    no_plot: Annotated[bool, typer.Option("--no-plot")] = False,
) -> None:
    """Train to the configured total epoch count."""

    run_train(config_path=config, env_file=env_file, resume=not no_resume, plot=not no_plot)


@app.command()
def evaluate(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint", "-k")] = None,
) -> None:
    """Evaluate a complete checkpoint on the configured test split."""

    run_evaluate(config_path=config, env_file=env_file, checkpoint=checkpoint)


@app.command()
def infer(
    checkpoint: Annotated[Path, typer.Option("--checkpoint", "-k")],
    input_path: Annotated[Path, typer.Option("--input", "-i")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Colorize one image or each supported image in a directory."""

    if device not in {"auto", "cpu", "cuda"}:
        typer.secho("--device must be one of: auto, cpu, cuda", fg="red", err=True)
        raise typer.Exit(code=1)
    try:
        selected_device = select_device(cast(Literal["auto", "cpu", "cuda"], device))
        summary = run_inference(
            checkpoint_path=checkpoint,
            input_path=input_path,
            output_directory=output,
            device=selected_device,
        )
    except (
        CheckpointError,
        FileExistsError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(inference_summary_dict(summary), sort_keys=True))


@app.command()
def prepare(
    source: Annotated[Path, typer.Option("--source")],
    metadata: Annotated[Path, typer.Option("--metadata")],
    output: Annotated[Path, typer.Option("--output")],
    selection: Annotated[Path | None, typer.Option("--selection")] = None,
    seed: Annotated[int, typer.Option("--seed")] = 1234,
    train_ratio: Annotated[float, typer.Option("--train-ratio")] = 0.8,
    validation_ratio: Annotated[float, typer.Option("--val-ratio")] = 0.1,
    test_ratio: Annotated[float, typer.Option("--test-ratio")] = 0.1,
    near_duplicate_threshold: Annotated[
        int, typer.Option("--near-duplicate-threshold", min=0, max=16)
    ] = 4,
) -> None:
    """Prepare deterministic paired PNG splits from a local RGB collection."""

    try:
        source_metadata = load_source_metadata(metadata)
        selection_manifest = None
        selection_sha256 = None
        if selection is not None:
            selection_manifest, selection_sha256 = load_source_selection(selection)
        manifest = prepare_dataset(
            source_root=source,
            metadata=source_metadata,
            output_root=output,
            seed=seed,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            test_ratio=test_ratio,
            near_duplicate_threshold=near_duplicate_threshold,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_sha256,
        )
    except (DataPreparationError, SourceSelectionError, OSError, ValueError) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            {
                "actual_counts": manifest.actual_counts.model_dump(mode="json"),
                "canonical_split_hash": manifest.canonical_split_hash,
                "preparation_algorithm_version": (manifest.preparation_algorithm_version),
                "schema_version": manifest.schema_version,
                "source_count": manifest.source_count,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
    )


@app.command("validate-data")
def validate_data(
    prepared: Annotated[Path, typer.Option("--prepared")],
    source: Annotated[Path | None, typer.Option("--source")] = None,
    selection: Annotated[Path | None, typer.Option("--selection")] = None,
) -> None:
    """Independently verify manifests, files, hashes, modes, and leakage rules."""

    try:
        selection_manifest = None
        selection_sha256 = None
        if selection is not None:
            selection_manifest, selection_sha256 = load_source_selection(selection)
        summary = validate_prepared_dataset(
            prepared,
            source_root=source,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_sha256,
        )
    except (DataValidationError, SourceSelectionError, OSError, ValueError) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            summary.model_dump(mode="json"),
            separators=(",", ":"),
            sort_keys=True,
        )
    )


@app.command()
def experiment(
    prepared: Annotated[Path, typer.Option("--prepared")],
    config: Annotated[Path, typer.Option("--config", "-c")],
    output: Annotated[Path, typer.Option("--output")],
    source: Annotated[Path | None, typer.Option("--source")] = None,
    selection: Annotated[Path | None, typer.Option("--selection")] = None,
    failure_count: Annotated[
        int,
        typer.Option("--failure-count", min=1),
    ] = 8,
) -> None:
    """Run a new governed experiment and publish a deterministic evidence bundle."""

    config_obj = _load_config(config, None, None)
    try:
        selection_manifest = None
        selection_sha256 = None
        if selection is not None:
            selection_manifest, selection_sha256 = load_source_selection(selection)
        summary = run_experiment_bundle(
            prepared_root=prepared,
            source_root=source,
            selection_path=selection,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_sha256,
            config=config_obj,
            output_root=output,
            failure_count=failure_count,
        )
    except (ExperimentEvidenceError, SourceSelectionError, OSError, ValueError) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            summary.model_dump(mode="json"),
            separators=(",", ":"),
            sort_keys=True,
        )
    )


@app.command("validate-experiment")
def validate_experiment(
    experiment_root: Annotated[Path, typer.Option("--experiment")],
    prepared: Annotated[Path | None, typer.Option("--prepared")] = None,
    source: Annotated[Path | None, typer.Option("--source")] = None,
    selection: Annotated[Path | None, typer.Option("--selection")] = None,
) -> None:
    """Independently validate an experiment bundle at a declared assurance level."""

    try:
        selection_manifest = None
        selection_sha256 = None
        if selection is not None:
            selection_manifest, selection_sha256 = load_source_selection(selection)
        summary = validate_experiment_bundle(
            experiment_root,
            prepared_root=prepared,
            source_root=source,
            selection_manifest=selection_manifest,
            selection_manifest_sha256=selection_sha256,
        )
    except (ExperimentValidationError, SourceSelectionError, OSError, ValueError) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            summary.model_dump(mode="json"),
            separators=(",", ":"),
            sort_keys=True,
        )
    )


@app.command("show-config")
def show_config(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
) -> None:
    """Render the effective typed configuration as JSON."""

    loaded = _load_config(config, env_file, None)
    typer.echo(json.dumps(loaded.model_dump(mode="json"), indent=2))


@app.command()
def info(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
) -> None:
    """Report runtime provenance, model size, contract, and dataset availability."""

    config_obj = _load_config(config, env_file, None)
    device = initialize_runtime(config_obj.runtime)
    model = build_model(config_obj)

    typer.echo(f"Active device: {device.type}")
    typer.echo(f"Model parameters: {count_trainable_parameters(model)}")
    typer.echo(
        "Output contract: RGB target [0, 1]; grayscale input [0, 1]; "
        "model output [0, 1]; sigmoid"
    )
    typer.echo(f"torch: {torch.__version__} ({torch.__file__})")
    typer.echo(
        f"torchvision: {getattr(torchvision, '__version__', 'unknown')} "
        f"({torchvision.__file__})"
    )
    typer.echo(f"numpy: {numpy.__version__} ({numpy.__file__})")
    typer.echo(f"Pillow: {getattr(PIL, '__version__', 'unknown')} ({PIL.__file__})")

    for split_name in ("train", "val", "test"):
        path = getattr(config_obj.directories.data, split_name)
        count, error = _count_pairs(path)
        if count is None:
            typer.echo(f"{split_name}: unavailable ({error})")
        else:
            typer.echo(f"{split_name}: {count} pairs ({path})")


def main(argv: list[str] | None = None) -> None:
    """Run the Typer application."""

    app(args=list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
