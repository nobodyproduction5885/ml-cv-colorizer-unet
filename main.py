"""Compatibility wrapper for launching the Image Colorizer CLI."""

from __future__ import annotations

from image_colorizer.cli import main as cli_main


def main() -> None:
    """Delegate to the same command surface as ``python -m image_colorizer.cli``."""

    cli_main()


if __name__ == "__main__":  # pragma: no cover - script entrypoint
    main()
