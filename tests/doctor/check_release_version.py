"""Reject release tags that disagree with package metadata before publishing."""

import ast
import os
from pathlib import Path
import tomllib


def read_package_version(path):
    # Parse instead of executing: the publish job has no installed package to import.
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__version__"
        ):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{path} does not assign __version__")


def main():
    tag = os.environ.get("CI_COMMIT_TAG", "")
    if not tag:
        raise SystemExit("CI_COMMIT_TAG is required for publishing")

    with Path("pyproject.toml").open("rb") as stream:
        project_version = tomllib.load(stream)["project"]["version"]
    package_version = read_package_version(Path("src/xylax/__init__.py"))
    tag_version = tag.removeprefix("v")

    if tag_version != project_version or tag_version != package_version:
        raise SystemExit(
            f"Release version mismatch: tag={tag!r}, "
            f"pyproject.toml={project_version!r}, "
            f"xylax.__version__={package_version!r}"
        )
    print(f"Release version verified: {project_version} (tag {tag})")


if __name__ == "__main__":
    main()
