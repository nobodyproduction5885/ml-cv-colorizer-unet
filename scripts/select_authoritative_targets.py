"""Create a canonical authoritative color-target selection from a local source tree."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from image_colorizer.data_preparation.source_selection import (  # noqa: E402
    create_source_selection,
    write_source_selection,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to replace existing selection: {args.output}")
    review: dict[str, Any] = {}
    if args.review is not None:
        review = json.loads(args.review.read_text(encoding="utf-8"))
    selection = create_source_selection(
        args.source,
        reviewed_include_paths=review.get("include_paths", []),
        reviewed_exclude_paths=review.get("exclude_paths", []),
        reviewed_pair_resolutions=review.get("pair_resolutions", {}),
        reviewed_group_mapping=review.get("group_mapping", {}),
    )
    write_source_selection(args.output, selection)
    print(
        json.dumps(
            {
                "algorithm_version": selection.algorithm_version,
                "selected_file_count": selection.selected_file_count,
                "excluded_file_count": selection.excluded_file_count,
                "pair_audit_summary": selection.pair_audit_summary.model_dump(mode="json"),
                "color_target_count": selection.color_target_selected_count,
                "low_chroma_target_count": selection.low_chroma_selected_count,
                "exact_grayscale_target_count": selection.exact_grayscale_selected_count,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
