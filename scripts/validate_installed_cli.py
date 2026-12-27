"""Build, install, and exercise the console script outside the source checkout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path


def _run(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"$ {' '.join(command)}")
    print(f"exit={result.returncode}")
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Installed CLI smoke command failed with exit {result.returncode}.")
    return result


def main() -> None:
    """Validate the committed package using the currently active Python environment."""

    repository_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="image-colorizer-installed-smoke-") as temp_name:
        temp_root = Path(temp_name)
        source_archive = temp_root / "source.zip"
        source_root = temp_root / "source"
        wheel_directory = temp_root / "wheel"
        outside_directory = temp_root / "outside"
        source_root.mkdir()
        wheel_directory.mkdir()
        outside_directory.mkdir()

        _run(
            [
                "git",
                "archive",
                "--format=zip",
                f"--output={source_archive}",
                "HEAD",
            ],
            cwd=repository_root,
        )
        with zipfile.ZipFile(source_archive) as archive:
            archive.extractall(source_root)

        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(wheel_directory),
                str(source_root),
            ],
            cwd=outside_directory,
        )
        wheels = list(wheel_directory.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected one wheel, found {len(wheels)}.")
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                str(wheels[0]),
            ],
            cwd=outside_directory,
        )

        clean_environment = dict(os.environ)
        clean_environment.pop("PYTHONPATH", None)
        executable_name = "image-colorizer.exe" if os.name == "nt" else "image-colorizer"
        console_script = Path(sysconfig.get_path("scripts")) / executable_name
        help_commands = (
            ["--help"],
            ["prepare", "--help"],
            ["validate-data", "--help"],
            ["show-config"],
            ["info"],
        )
        for arguments in help_commands:
            _run(
                [str(console_script), *arguments],
                cwd=outside_directory,
                environment=clean_environment,
            )
        for command_name in ("experiment", "validate-experiment"):
            help_result = _run(
                [str(console_script), command_name, "--help"],
                cwd=outside_directory,
                environment=clean_environment,
            )
            if "--selection" not in help_result.stdout:
                raise RuntimeError(f"Installed {command_name} help does not expose --selection.")

        provenance = _run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib.resources, image_colorizer, json; "
                    "from image_colorizer.data_preparation.preparation "
                    "import resolve_code_sha; "
                    "resource = importlib.resources.files('image_colorizer')"
                    ".joinpath('default_config.json'); "
                    "print(json.dumps({'module': image_colorizer.__file__, "
                    "'default_config_available': resource.is_file(), "
                    "'code_sha': resolve_code_sha()}))"
                ),
            ],
            cwd=outside_directory,
            environment=clean_environment,
        )
        evidence = json.loads(provenance.stdout)
        module_path = Path(evidence["module"]).resolve()
        if module_path.is_relative_to(repository_root):
            raise RuntimeError(f"Installed package resolved inside checkout: {module_path}")
        if not evidence["default_config_available"]:
            raise RuntimeError("Packaged default configuration was not installed.")
        if evidence["code_sha"] is not None:
            raise RuntimeError(
                "Installed wheel without embedded provenance reported a Git SHA: "
                f"{evidence['code_sha']}"
            )
        print(
            json.dumps(
                {
                    "code_sha": None,
                    "installed_cli_smoke": "passed",
                    "module": str(module_path),
                    "default_config_available": True,
                    "working_directory": str(outside_directory),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
