import subprocess
import sys


def run_python(*args):
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_import_warns_about_xylax_rename_at_the_importing_line():
    result = run_python("-c", "import justdata")
    assert result.returncode == 0, result.stderr
    # Default filters show FutureWarning; "<string>:1" is the importer, not justdata.
    assert (
        "<string>:1: FutureWarning: justdata has been renamed to xylax" in result.stderr
    )


def test_submodule_import_warns_about_xylax_rename():
    result = run_python(
        "-W", "error::FutureWarning", "-c", "import justdata.corruptions"
    )
    assert result.returncode != 0
    assert "FutureWarning: justdata has been renamed to xylax" in result.stderr
