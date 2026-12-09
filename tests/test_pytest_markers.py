"""Suite scaffolding: directory-scoped pytest markers select only their own tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

_REPO_ROOT = Path(__file__).parents[1]
_ROOT_FILE = "tests/test_modalities.py"
_ACOUSTIC_FILE = "tests/acoustic/test_labels.py"
_EXPRESSIONS = {
    "not acoustic": (_ROOT_FILE, _ACOUSTIC_FILE),
    "acoustic": (_ACOUSTIC_FILE, _ROOT_FILE),
}

# Collects both files once per ``-m`` expression in a single interpreter, so the suite
# pays pytest and plugin start-up once; prints each run's exit code and selected ids.
_COLLECT_PROBE = """
import json, sys, pytest

class Selected:
    def pytest_collection_finish(self, session):
        self.node_ids = [item.nodeid for item in session.items]

files, results = sys.argv[1:3], {}
for expression in sys.argv[3:]:
    selected = Selected()
    code = pytest.main(
        ["-p", "no:cacheprovider", "--collect-only", "-q", "-m", expression, *files],
        plugins=[selected],
    )
    results[expression] = [int(code), selected.node_ids]
print(json.dumps(results))
"""


def test_acoustic_marker_applies_only_to_tests_under_acoustic_directory() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _COLLECT_PROBE,
            _ROOT_FILE,
            _ACOUSTIC_FILE,
            *_EXPRESSIONS,
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = json.loads(proc.stdout.strip().splitlines()[-1])
    for expression, (selected, deselected) in _EXPRESSIONS.items():
        code, node_ids = results[expression]
        assert code == 0, (expression, proc.stdout)
        assert any(node_id.startswith(f"{selected}::") for node_id in node_ids), (
            expression,
            node_ids,
        )
        assert not any(node_id.startswith(f"{deselected}::") for node_id in node_ids), (
            expression,
            node_ids,
        )
