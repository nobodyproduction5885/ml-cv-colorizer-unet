"""Generate tiny RGB/grayscale pairs from the tracked JSON specification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

SPEC_PATH = Path(__file__).with_name("spec.json")


def _load_spec() -> dict[str, Any]:
    with SPEC_PATH.open(encoding="utf-8") as handle:
        return dict(json.load(handle))


def generate_dataset(destination: Path) -> dict[str, Path]:
    """Generate separate deterministic train/validation/test identities."""

    spec = _load_spec()
    width = int(spec["width"])
    height = int(spec["height"])
    split_paths: dict[str, Path] = {}

    for split, samples in spec["splits"].items():
        split_path = destination / split
        split_path.mkdir(parents=True, exist_ok=True)
        split_paths[split] = split_path

        for sample in samples:
            sample_id = str(sample["id"])
            first = tuple(int(value) for value in sample["colors"][0])
            second = tuple(int(value) for value in sample["colors"][1])
            target = Image.new("RGB", (width, height))
            pixels = target.load()
            assert pixels is not None
            for y in range(height):
                for x in range(width):
                    pixels[x, y] = first if (x + y) % 2 == 0 else second

            after_path = split_path / f"{sample_id}_after.png"
            before_path = split_path / f"{sample_id}_before.png"
            target.save(after_path)
            target.convert("L").save(before_path)

    return split_paths


__all__ = ["SPEC_PATH", "generate_dataset"]
