"""Suite scaffolding: directory-scoped pytest markers select only their own tests."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).parents[1]
_ROOT_FILE = "tests/test_modalities.py"
_ACOUSTIC_FILE = "tests/acoustic/test_labels.py"


@pytest.mark.parametrize(
    ("expression", "selected", "deselected"),
    [
        ("not acoustic", _ROOT_FILE, _ACOUSTIC_FILE),
        ("acoustic", _ACOUSTIC_FILE, _ROOT_FILE),
    ],
)
def test_acoustic_marker_applies_only_to_tests_under_acoustic_directory(
    expression: str, selected: str, deselected: str
) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--collect-only",
            "-q",
            "-m",
            expression,
            _ROOT_FILE,
            _ACOUSTIC_FILE,
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    node_ids = [line for line in proc.stdout.splitlines() if "::" in line]
    assert any(node_id.startswith(f"{selected}::") for node_id in node_ids), proc.stdout
    assert not any(node_id.startswith(f"{deselected}::") for node_id in node_ids), (
        proc.stdout
    )
