"""First-class checkpoint-backed image inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

from dataset import SUPPORTED_IMAGE_SUFFIXES
from image_colorizer.configuration import AppConfig
from image_colorizer.preprocessing import preprocess_inference_input, rgb_tensor_to_image
from image_colorizer.training import CheckpointError, build_model, load_checkpoint, read_checkpoint


@dataclass(slots=True)
class InferenceSummary:
    """Machine-readable summary of exported RGB images."""

    checkpoint: str
    input: str
    output_directory: str
    processed: int
    outputs: list[str]
    device: str


def _discover_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported input image format: {input_path.suffix or '<none>'}")
        return [input_path]
    if input_path.is_dir():
        images = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"No supported images found in directory: {input_path}")
        return images
    raise FileNotFoundError(f"Inference input does not exist: {input_path}")


def _config_from_checkpoint(checkpoint: dict[str, Any]) -> AppConfig:
    try:
        return AppConfig.model_validate(checkpoint["effective_config"])
    except Exception as exc:
        raise CheckpointError(f"Checkpoint effective configuration is invalid: {exc}") from exc


def run_inference(
    *,
    checkpoint_path: Path,
    input_path: Path,
    output_directory: Path,
    device: torch.device,
) -> InferenceSummary:
    """Load a real checkpoint and export bounded RGB predictions."""

    checkpoint = read_checkpoint(checkpoint_path, device)
    config = _config_from_checkpoint(checkpoint)
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device, config=config)
    model.eval()

    inputs = _discover_inputs(input_path)
    output_directory.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []

    for source in inputs:
        destination = output_directory / source.name
        if source.resolve() == destination.resolve():
            raise ValueError(f"Refusing to overwrite inference input: {source}")
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {destination}")

        try:
            with Image.open(source) as image:
                grayscale = preprocess_inference_input(
                    image,
                    height=config.training.img_height,
                    width=config.training.img_width,
                    resize_policy=config.preprocessing.resize_policy,
                )
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Unable to decode input image '{source}': {exc}") from exc

        with torch.no_grad():
            prediction = model(grayscale.unsqueeze(0).to(device))[0]
        rgb_image = rgb_tensor_to_image(prediction)
        rgb_image.save(destination)
        outputs.append(str(destination))

    return InferenceSummary(
        checkpoint=str(checkpoint_path),
        input=str(input_path),
        output_directory=str(output_directory),
        processed=len(outputs),
        outputs=outputs,
        device=device.type,
    )


def inference_summary_dict(summary: InferenceSummary) -> dict[str, Any]:
    """Return a JSON-serializable summary."""

    return asdict(summary)


__all__ = ["InferenceSummary", "inference_summary_dict", "run_inference"]
