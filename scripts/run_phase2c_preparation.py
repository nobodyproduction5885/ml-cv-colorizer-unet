"""Run Phase 2C preparation in the foreground and write bound process evidence."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from image_colorizer.data_preparation.canonical import (  # noqa: E402
    sha256_bytes,
    sha256_file,
)
from image_colorizer.data_preparation.pilot_evidence import (  # noqa: E402
    Phase2CPreparationProcessEvidenceV1,
    finalize_preparation_evidence,
    normalized_preparation_command,
    output_path_identity,
    tree_snapshot,
    write_evidence,
)
from image_colorizer.data_preparation.schemas import (  # noqa: E402
    RootManifest,
    ValidationSummary,
)


def _matching_processes(output: Path) -> tuple[bool, list[int]]:
    """Find surviving preparation commands that still name the exact output."""

    output_token = output.resolve().as_posix().casefold()
    if os.name == "nt":
        script = (
            "Get-CimInstance Win32_Process | "
            "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
        )
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", script],
                capture_output=True,
                check=True,
                text=True,
            )
            raw = json.loads(result.stdout or "[]")
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
            return False, []
        rows = raw if isinstance(raw, list) else [raw]
        matches = []
        for row in rows:
            command = str(row.get("CommandLine") or "").replace("\\", "/").casefold()
            process_id = int(row.get("ProcessId") or 0)
            if (
                process_id not in {0, os.getpid()}
                and "image_colorizer.cli" in command
                and "prepare" in command
                and output_token in command
            ):
                matches.append(process_id)
        return True, sorted(set(matches))

    process_root = Path("/proc")
    if not process_root.is_dir():
        return False, []
    matches = []
    try:
        for candidate in process_root.iterdir():
            if not candidate.name.isdigit() or int(candidate.name) == os.getpid():
                continue
            try:
                command = (
                    (candidate / "cmdline")
                    .read_bytes()
                    .replace(b"\0", b" ")
                    .decode(errors="replace")
                    .casefold()
                )
            except OSError:
                continue
            if (
                "image_colorizer.cli" in command
                and "prepare" in command
                and output_token in command.replace("\\", "/")
            ):
                matches.append(int(candidate.name))
    except OSError:
        return False, []
    return True, sorted(matches)


def run_phase2c_preparation(
    *,
    source: Path,
    metadata: Path,
    selection: Path,
    output: Path,
    evidence_output: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    near_duplicate_threshold: int,
) -> Phase2CPreparationProcessEvidenceV1:
    """Own one clean foreground preparation and its source-bound validation."""

    if os.path.lexists(output):
        raise ValueError(f"Preparation destination must be absent: {output}")
    if evidence_output.exists():
        raise ValueError(f"Refusing to replace existing evidence: {evidence_output}")
    python_executable = Path(sys.executable)
    command = normalized_preparation_command(
        python_executable=python_executable,
        source=source,
        metadata=metadata,
        selection=selection,
        output=output,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        near_duplicate_threshold=near_duplicate_threshold,
    )
    source_before = tree_snapshot(source)
    selection_before = sha256_file(selection)
    started_at = datetime.now(UTC)
    monotonic_start = time.perf_counter()
    process = subprocess.Popen(command, cwd=REPOSITORY_ROOT)
    exit_code = process.wait()
    duration = time.perf_counter() - monotonic_start
    ended_at = datetime.now(UTC)
    process_scan_succeeded, surviving_process_ids = _matching_processes(output)
    if exit_code != 0:
        raise RuntimeError(
            f"Foreground preparation exited {exit_code}; no success evidence was written."
        )
    if not process_scan_succeeded or surviving_process_ids:
        raise RuntimeError(
            "Unable to prove that no matching preparation process survived: "
            f"scan_succeeded={process_scan_succeeded}, pids={surviving_process_ids}."
        )
    source_after = tree_snapshot(source)
    selection_after = sha256_file(selection)
    manifest_bytes = (output / "manifest.json").read_bytes()
    manifest = RootManifest.model_validate_json(manifest_bytes)

    validation_command = [
        python_executable.resolve().as_posix(),
        "-m",
        "image_colorizer.cli",
        "validate-data",
        "--prepared",
        output.resolve().as_posix(),
        "--source",
        source.resolve().as_posix(),
        "--selection",
        selection.resolve().as_posix(),
    ]
    validation_process = subprocess.run(
        validation_command,
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )
    if validation_process.returncode != 0:
        raise RuntimeError(
            "Source-bound validation failed after preparation: "
            f"{validation_process.stderr.strip()}"
        )
    validation = ValidationSummary.model_validate_json(validation_process.stdout)
    evidence = Phase2CPreparationProcessEvidenceV1(
        normalized_command=command,
        source_before=source_before,
        source_after=source_after,
        selection_manifest_sha256_before=selection_before,
        selection_manifest_sha256_after=selection_after,
        output_path_identity=output_path_identity(output),
        destination_initially_absent=True,
        started_at_utc=started_at,
        ended_at_utc=ended_at,
        monotonic_duration_seconds=duration,
        exit_code=exit_code,
        process_scan_succeeded=process_scan_succeeded,
        surviving_matching_process_ids=surviving_process_ids,
        no_surviving_matching_child_process=True,
        prepared_root_manifest_sha256=sha256_bytes(manifest_bytes),
        canonical_split_hash=manifest.canonical_split_hash,
        prepared_file_count=tree_snapshot(output).file_count,
        source_bound_validation_exit_code=validation_process.returncode,
        source_bound_validation_result=validation,
        evidence_sha256="0" * 64,
    )
    evidence = finalize_preparation_evidence(evidence)
    write_evidence(evidence_output, evidence)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence-output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--near-duplicate-threshold", type=int, default=4)
    args = parser.parse_args()
    evidence = run_phase2c_preparation(
        source=args.source,
        metadata=args.metadata,
        selection=args.selection,
        output=args.output,
        evidence_output=args.evidence_output,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    print(
        json.dumps(
            {
                "evidence": str(args.evidence_output),
                "evidence_sha256": evidence.evidence_sha256,
                "prepared_root_manifest_sha256": (evidence.prepared_root_manifest_sha256),
                "canonical_split_hash": evidence.canonical_split_hash,
                "exit_code": evidence.exit_code,
                "source_bound_validation_exit_code": (evidence.source_bound_validation_exit_code),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
