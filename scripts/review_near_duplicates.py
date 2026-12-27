"""Create deterministic local review evidence for prepared near-duplicate pairs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from image_colorizer.data_preparation.pilot_evidence import (  # noqa: E402
    MANUAL_DISPOSITIONS,
    ManualNearDuplicateDisposition,
    build_near_review_evidence,
    write_evidence,
)
from image_colorizer.data_preparation.schemas import (  # noqa: E402
    ManifestEntry,
    RootManifest,
    SplitManifest,
)

CONTACT_SIZE = (160, 160)
PAIRS_PER_SHEET = 12


def _entries(prepared: Path, root: RootManifest) -> dict[str, ManifestEntry]:
    result: dict[str, ManifestEntry] = {}
    for split, relative in root.split_manifests.items():
        manifest = SplitManifest.model_validate_json(
            (prepared / relative).read_text(encoding="utf-8")
        )
        if manifest.split != split:
            raise ValueError("Split manifest disagrees with root.")
        result.update((entry.source_id, entry) for entry in manifest.entries)
    return result


def _load_decisions(path: Path) -> dict[str, ManualNearDuplicateDisposition]:
    duplicate_keys: list[str] = []

    def strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                duplicate_keys.append(key)
            result[key] = value
        return result

    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)
    if duplicate_keys:
        raise ValueError(
            f"Near-duplicate decisions contain duplicate keys: {sorted(set(duplicate_keys))}"
        )
    if not isinstance(raw, dict) or set(raw) != {"pair_dispositions"}:
        raise ValueError("Decisions must contain only pair_dispositions.")
    decisions = raw["pair_dispositions"]
    if not isinstance(decisions, dict):
        raise ValueError("pair_dispositions must be an object.")
    if any(value not in MANUAL_DISPOSITIONS for value in decisions.values()):
        raise ValueError(
            "Manual near-duplicate decisions may only use ACCEPTED_BENIGN, "
            "EXCLUDE_FROM_PILOT, or UNRESOLVED; SAME_SPLIT and GROUPED are derived."
        )
    return decisions


def _contact_sheet(
    prepared: Path,
    pairs: list[dict[str, Any]],
    by_id: dict[str, ManifestEntry],
    output: Path,
) -> None:
    width = CONTACT_SIZE[0] * 2
    row_height = CONTACT_SIZE[1] + 34
    canvas = Image.new("RGB", (width, row_height * len(pairs)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, pair in enumerate(pairs):
        y = row * row_height
        for column, side in enumerate(("left", "right")):
            entry = by_id[pair[f"{side}_source_id"]]
            with Image.open(prepared / entry.rgb_output_path) as opened:
                image = opened.convert("RGB")
                image.thumbnail(CONTACT_SIZE, Image.Resampling.LANCZOS)
            x = column * CONTACT_SIZE[0] + (CONTACT_SIZE[0] - image.width) // 2
            canvas.paste(image, (x, y + (CONTACT_SIZE[1] - image.height) // 2))
        label = (
            f"d={pair['hamming_distance']}  {pair['left_source_id']} | "
            f"{pair['right_source_id']}"
        )
        draw.text((4, y + CONTACT_SIZE[1] + 4), label, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", compress_level=9, optimize=False)


def review_near_duplicates(
    prepared: Path,
    *,
    decisions_path: Path | None = None,
    json_output: Path,
    csv_output: Path,
    contact_sheets: Path,
    contact_scope: str = "unresolved",
) -> dict[str, Any]:
    """Classify deterministic near pairs without auto-grouping arbitrary dHash matches."""

    root = RootManifest.model_validate_json(
        (prepared / "manifest.json").read_text(encoding="utf-8")
    )
    if root.source_selection is None:
        raise ValueError("Phase 2C near-review evidence requires a selection-bound manifest.")
    by_id = _entries(prepared, root)
    decisions = _load_decisions(decisions_path) if decisions_path is not None else {}
    evidence = build_near_review_evidence(
        prepared=prepared,
        selection_manifest_sha256=root.source_selection.selection_manifest_sha256,
        decisions=decisions,
    )
    rows = [
        {
            **record.model_dump(mode="json"),
            "left_source_relative_path": by_id[record.left_source_id].source_relative_path,
            "right_source_relative_path": by_id[record.right_source_id].source_relative_path,
        }
        for record in evidence.dispositions
    ]
    unresolved = [row for row in rows if row["cross_split"] and row["disposition"] == "UNRESOLVED"]
    if json_output.exists() or csv_output.exists() or contact_sheets.exists():
        raise ValueError("Refusing to replace existing near-duplicate review outputs.")
    json_output.parent.mkdir(parents=True, exist_ok=True)
    write_evidence(json_output, evidence)
    with csv_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["pair_key"])
        writer.writeheader()
        writer.writerows(rows)
    contact_sheets.mkdir(parents=True)
    contact_rows = rows if contact_scope == "all" else unresolved
    if contact_scope not in {"all", "unresolved"}:
        raise ValueError("contact_scope must be 'all' or 'unresolved'.")
    for index in range(0, len(contact_rows), PAIRS_PER_SHEET):
        _contact_sheet(
            prepared,
            contact_rows[index : index + PAIRS_PER_SHEET],
            by_id,
            contact_sheets / f"unresolved-{index // PAIRS_PER_SHEET + 1:04d}.png",
        )
    return evidence.model_dump(mode="json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--json-output", required=True, type=Path)
    parser.add_argument("--csv-output", required=True, type=Path)
    parser.add_argument("--contact-sheets", required=True, type=Path)
    parser.add_argument(
        "--contact-scope",
        choices=("unresolved", "all"),
        default="unresolved",
    )
    args = parser.parse_args()
    report = review_near_duplicates(
        args.prepared,
        decisions_path=args.decisions,
        json_output=args.json_output,
        csv_output=args.csv_output,
        contact_sheets=args.contact_sheets,
        contact_scope=args.contact_scope,
    )
    print(
        json.dumps(
            {
                "cross_split_pairs": report["cross_split_count"],
                "unresolved_pairs": report["unresolved_count"],
                "review": str(args.json_output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
