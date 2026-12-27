"""Pillow-only deterministic five-panel failure comparison grids."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from .evaluation import PanelRow
from .schemas import GRID_SEPARATOR_RGB, GRID_SEPARATOR_WIDTH, FailureSelection


def expected_grid_dimensions(
    *,
    selected_count: int,
    panel_width: int,
    panel_height: int,
) -> tuple[int, int]:
    """Derive fixed grid dimensions from policy and selected row count."""

    if selected_count < 1 or panel_width < 1 or panel_height < 1:
        raise ValueError("Grid row count and panel dimensions must be positive.")
    width = panel_width * 5 + GRID_SEPARATOR_WIDTH * 4
    height = panel_height * selected_count + GRID_SEPARATOR_WIDTH * (selected_count - 1)
    return width, height


def comparison_grid_bytes(
    *,
    selection: FailureSelection,
    panels: dict[str, PanelRow],
    panel_width: int,
    panel_height: int,
) -> bytes:
    """Render fixed rows and panels as a metadata-free lossless RGB PNG."""

    width, height = expected_grid_dimensions(
        selected_count=len(selection.selected_source_ids),
        panel_width=panel_width,
        panel_height=panel_height,
    )
    grid = Image.new("RGB", (width, height), GRID_SEPARATOR_RGB)
    for row_index, source_id in enumerate(selection.selected_source_ids):
        try:
            row = panels[source_id]
        except KeyError as exc:
            raise ValueError(f"Missing grid panels for selected source ID {source_id!r}.") from exc
        if len(row) != 5:
            raise ValueError("Every comparison-grid row must contain exactly five panels.")
        y = row_index * (panel_height + GRID_SEPARATOR_WIDTH)
        for panel_index, panel in enumerate(row):
            rgb = panel.convert("RGB")
            if rgb.size != (panel_width, panel_height):
                raise ValueError(
                    f"Grid panel for {source_id!r} has size {rgb.size}; "
                    f"expected {(panel_width, panel_height)}."
                )
            x = panel_index * (panel_width + GRID_SEPARATOR_WIDTH)
            grid.paste(rgb, (x, y))
    buffer = io.BytesIO()
    grid.save(
        buffer,
        format="PNG",
        compress_level=9,
        optimize=False,
    )
    return buffer.getvalue()


def verify_grid_file(path: Path, expected_size: tuple[int, int]) -> None:
    """Reopen and verify mode, dimensions, and format."""

    try:
        with Image.open(path) as image:
            image.load()
            if image.format != "PNG":
                raise ValueError(f"Comparison grid format is {image.format}, expected PNG.")
            if image.mode != "RGB":
                raise ValueError(f"Comparison grid mode is {image.mode}, expected RGB.")
            if image.size != expected_size:
                raise ValueError(f"Comparison grid size is {image.size}, expected {expected_size}.")
    except OSError as exc:
        raise ValueError(f"Unable to decode comparison grid '{path}': {exc}") from exc


__all__ = [
    "comparison_grid_bytes",
    "expected_grid_dimensions",
    "verify_grid_file",
]
