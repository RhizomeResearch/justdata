"""Smoke tests that keep the runnable examples under ``examples/`` working.

Every argparse example must import and print ``--help``; examples that need no network
or downloaded dataset run end to end with small arguments. Plot examples write into
``tmp_path``, never ``docs/assets``.
"""

from __future__ import annotations

import importlib.util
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

# Example (relative to examples/) -> extra CLI arguments; "{tmp}" becomes the example's
# own directory and "{small_image}" a 160 x 120 copy of the docs photo, which keeps
# NumPy rendering quick.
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
    "text/uk_lex_and_text_classification.py": (),
    "multimodal/vision_text_benchmarks.py": (),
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

# Runs every end-to-end example as ``__main__`` in one interpreter, each in its own
# working directory, so the suite pays the JAX/matplotlib start-up once instead of per
# example while the examples stay out of the pytest process (some register global
# source loaders). Results are rewritten after each example so a crash still
# attributes every finished one.
_RUN_PROBE = """
import json, os, runpy, sys, traceback
results_path, plan = sys.argv[1], json.loads(sys.argv[2])
results = {}
for relative, path, cwd, arguments in plan:
    print(f"running {relative}", file=sys.stderr, flush=True)
    os.chdir(cwd)
    sys.argv = [path, *arguments]
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        results[relative] = None if exc.code in (0, None) else f"exit {exc.code}"
    except BaseException:
        results[relative] = traceback.format_exc()
    else:
        results[relative] = None
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
    with open(results_path, "w") as handle:
        json.dump(results, handle)
"""


def _arguments(template: tuple[str, ...], directory: Path) -> list[str]:
    if "{small_image}" in template:
        photo = EXAMPLES.parent / "docs" / "assets" / "inputs" / "scene.jpg"
        Image.open(photo).resize((160, 120)).save(directory / "small.jpg")
    return [
        arg.replace("{tmp}", str(directory)).replace(
            "{small_image}", str(directory / "small.jpg")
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


@pytest.fixture(scope="module")
def example_runs(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
):
    """Run the offline and (with matplotlib) plot examples once; map each to its outcome.

    Only the examples the session selected run, so a focused rerun of one example
    does not pay for all of them; with no example test selected, every one runs.
    """
    root = tmp_path_factory.mktemp("examples")
    runs = {relative: arguments for relative, arguments in OFFLINE_RUNS.items()}
    if importlib.util.find_spec("matplotlib") is not None:
        runs |= {
            relative: (*template, "--output-dir", "{tmp}")
            for relative, (template, _) in PLOT_RUNS.items()
        }
    selected = {
        item.callspec.params["relative"]
        for item in request.session.items
        if isinstance(item, pytest.Function)
        and item.function
        in (test_offline_example_runs, test_plot_example_writes_figures)
    }
    if selected:
        runs = {relative: runs[relative] for relative in selected if relative in runs}
    plan = []
    directories = {}
    for relative, template in sorted(runs.items()):
        directory = root / relative.replace("/", "-").removesuffix(".py")
        directory.mkdir()
        directories[relative] = directory
        plan.append(
            (
                relative,
                str(EXAMPLES / relative),
                str(directory),
                _arguments(template, directory),
            )
        )
    results_path = root / "results.json"
    result = _run(["-c", _RUN_PROBE, str(results_path), json.dumps(plan)], root)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    return results, directories, result.stderr[-4000:], result.returncode


def _assert_example_ran(example_runs, relative: str) -> Path:
    results, directories, stderr, _ = example_runs
    assert relative in results, f"runner stopped before {relative} finished:\n{stderr}"
    assert results[relative] is None, results[relative]
    return directories[relative]


def test_every_argparse_example_prints_help(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    result = _run(["-c", _HELP_PROBE, *map(str, ARGPARSE_EXAMPLES)], tmp_path)
    assert result.returncode == 0, result.stderr
    failures = json.loads(result.stdout.strip().splitlines()[-1])
    assert failures == {}


def test_offline_and_plot_runs_cover_existing_examples() -> None:
    for relative in (*OFFLINE_RUNS, *PLOT_RUNS):
        assert (EXAMPLES / relative).is_file(), relative


def test_example_runner_exits_cleanly(example_runs) -> None:
    """The shared interpreter exits 0, so no example breaks interpreter shutdown."""
    _, _, stderr, returncode = example_runs
    assert returncode == 0, stderr


@pytest.mark.parametrize("relative", sorted(OFFLINE_RUNS))
def test_offline_example_runs(relative: str, example_runs) -> None:
    _assert_example_ran(example_runs, relative)


@pytest.mark.parametrize("relative", sorted(PLOT_RUNS))
def test_plot_example_writes_figures(relative: str, example_runs) -> None:
    pytest.importorskip("matplotlib")
    directory = _assert_example_ran(example_runs, relative)
    for name in PLOT_RUNS[relative][1]:
        assert (directory / name).stat().st_size > 0, name
