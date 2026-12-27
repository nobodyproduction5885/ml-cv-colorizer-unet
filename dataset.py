"""Dataset helpers for paired colorization files.

Each ``*_after`` RGB target is authoritative. The model's grayscale input is
derived from that exact target after spatial augmentation and resizing. The
matching ``*_before`` file remains part of the on-disk pairing contract and can
be used for inspection, but is not trusted as a separately processed source.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from image_colorizer.preprocessing import ResizePolicy, SpatialTransform, preprocess_target

SUPPORTED_IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


class PairedImageDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load RGB targets and derive aligned grayscale inputs in ``[0, 1]``."""

    def __init__(
        self,
        directory: str | Path,
        *,
        height: int | None = None,
        width: int | None = None,
        resize_policy: ResizePolicy = "stretch-bilinear-v1",
        spatial_transform: SpatialTransform | None = None,
    ) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.directory}")
        if (height is None) != (width is None):
            raise ValueError("Dataset height and width must be provided together.")

        self.height = height
        self.width = width
        self.resize_policy = resize_policy
        self.spatial_transform = spatial_transform
        self.image_pairs = self._collect_image_pairs(self.directory)

    def __len__(self) -> int:
        return len(self.image_pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        before_path, after_path = self.image_pairs[index]
        # Open the before image as a format/readability check without treating it
        # as an independently transformed scientific source.
        with Image.open(before_path) as before_image:
            before_image.verify()
        with Image.open(after_path) as after_image:
            target_image = after_image.convert("RGB")

        height = self.height if self.height is not None else target_image.height
        width = self.width if self.width is not None else target_image.width
        return preprocess_target(
            target_image,
            height=height,
            width=width,
            resize_policy=self.resize_policy,
            spatial_transform=self.spatial_transform,
        )

    @staticmethod
    def _collect_image_pairs(directory: Path) -> list[tuple[Path, Path]]:
        pairs: list[tuple[Path, Path]] = []
        for before_path in sorted(directory.iterdir()):
            if (
                not before_path.is_file()
                or before_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES
            ):
                continue
            if "_before" not in before_path.stem:
                continue

            after_name = before_path.name.replace("_before", "_after")
            after_path = directory / after_name
            if not after_path.is_file():
                raise FileNotFoundError(
                    f"Missing matching '_after' image for '{before_path.name}' "
                    f"in '{directory}'."
                )
            pairs.append((before_path, after_path))

        if not pairs:
            raise ValueError(
                f"No paired images were found in '{directory}'. "
                "Ensure files follow the '<name>_before/<name>_after' pattern."
            )
        return pairs


__all__ = ["SUPPORTED_IMAGE_SUFFIXES", "PairedImageDataset"]
