"""Smoke tests that keep the runnable examples under ``examples/`` working.

Every argparse example must import and print ``--help``; examples that need no network
or downloaded dataset run end to end with small arguments. Plot examples write into
``tmp_path``, never ``docs/assets``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ARGPARSE_EXAMPLES = sorted(
    path
    for path in EXAMPLES.rglob("*.py")
    if "__pycache__" not in path.parts and "argparse" in path.read_text()
)

# Example (relative to examples/) -> extra CLI arguments; "{tmp}" becomes tmp_path and
# "{small_image}" a 160 x 120 copy of the docs photo, which keeps NumPy rendering quick.
OFFLINE_RUNS: dict[str, tuple[str, ...]] = {
    "sources/folder_layouts.py": ("--work-dir", "{tmp}"),
    "sources/manifests.py": ("--work-dir", "{tmp}"),
    "sources/in_memory.py": (),
    "sources/wrap_any_sequence.py": (),
    "sources/custom_uri_scheme.py": ("--data-dir", "{tmp}"),
    "vision/custom_arrow_parquet_and_wrap.py": (
        "--route",
        "parquet",
        "--num-examples",
        "8",
        "--batch-size",
        "4",
        "--work-dir",
        "{tmp}",
    ),
    "vision/semantic_targets.py": (),
    "vision/equinox_training_loop.py": ("--num-examples", "8"),
}
# Plot example -> (extra CLI arguments, figures it must write).
PLOT_RUNS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "vision/plot_augmentations.py": (
        ("--samples", "2"),
        ("vision-augmentations.jpg", "vision-dinov2-crops.jpg"),
    ),
    "vision/plot_segmentation.py": (("--samples", "2"), ("vision-segmentation.jpg",)),
    "vision/plot_corruptions.py": (
        ("--image", "{small_image}", "--horizon-row", "74"),
        ("vision-corruptions.jpg", "vision-conditions.jpg"),
    ),
    "acoustic/plot_frontends.py": ((), ("acoustic-frontends.jpg",)),
    "acoustic/plot_augmentations.py": (
        ("--samples", "1"),
        ("acoustic-augmentations.jpg",),
    ),
    "acoustic/plot_corruptions.py": ((), ("acoustic-corruptions.jpg",)),
}

_HELP_PROBE = """
import json, runpy, sys
failures = {}
for path in sys.argv[1:]:
    sys.argv = [path, "--help"]
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            failures[path] = f"exit {exc.code}"
    except Exception as exc:
        failures[path] = f"{type(exc).__name__}: {exc}"
    else:
        failures[path] = "did not exit after --help"
print(json.dumps(failures))
"""


def _arguments(template: tuple[str, ...], tmp_path: Path) -> list[str]:
    if "{small_image}" in template:
        photo = EXAMPLES.parent / "docs" / "assets" / "inputs" / "scene.jpg"
        Image.open(photo).resize((160, 120)).save(tmp_path / "small.jpg")
    return [
        arg.replace("{tmp}", str(tmp_path)).replace(
            "{small_image}", str(tmp_path / "small.jpg")
        )
        for arg in template
    ]


def _run(arguments: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )


def test_every_argparse_example_prints_help(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    result = _run(["-c", _HELP_PROBE, *map(str, ARGPARSE_EXAMPLES)], tmp_path)
    assert result.returncode == 0, result.stderr
    failures = json.loads(result.stdout.strip().splitlines()[-1])
    assert failures == {}


def test_offline_and_plot_runs_cover_existing_examples() -> None:
    for relative in (*OFFLINE_RUNS, *PLOT_RUNS):
        assert (EXAMPLES / relative).is_file(), relative


@pytest.mark.parametrize("relative", sorted(OFFLINE_RUNS))
def test_offline_example_runs(relative: str, tmp_path: Path) -> None:
    arguments = _arguments(OFFLINE_RUNS[relative], tmp_path)
    result = _run([str(EXAMPLES / relative), *arguments], tmp_path)
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize("relative", sorted(PLOT_RUNS))
def test_plot_example_writes_figures(relative: str, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    template, figures = PLOT_RUNS[relative]
    arguments = _arguments(template, tmp_path)
    result = _run(
        [str(EXAMPLES / relative), *arguments, "--output-dir", str(tmp_path)],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    for name in figures:
        assert (tmp_path / name).stat().st_size > 0, name
