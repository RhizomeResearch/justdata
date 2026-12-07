"""Build sources from Python data with ``from_records``, ``from_columns``, and ``project``.

- ``from_records``: a list of dicts (rows). Values must be Arrow-convertible: scalars,
  strings, bytes, or 1-D lists; encoded image bytes are fine.
- ``from_columns``: a mapping of equal-length columns, here file paths checked against
  ``base_dir``.
- ``project``: rename columns, map string labels, and drop unmapped columns on *any*
  source, including builders without projection keywords (``from_folder``, ``wrap``).
  ``class_to_index`` maps string labels only; reorder ``from_folder`` class indices
  with its ``classes=`` argument instead.

Decoded arrays (``[H, W]`` masks, waveforms) are not Arrow columns: serve those with
``wrap`` (see ``wrap_any_sequence.py``). Runs offline.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import tempfile
from typing import Any

import jax
import numpy as np
from PIL import Image

import justdata
from justdata.core import LoaderOptions
from justdata.sources import from_columns, from_records, project
import justdata.vision  # noqa: F401 - registers vision presets
from justdata.vision import VisionClassificationSpec

SPECIES = ("cat", "dog")


def png_bytes(seed: int) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (36, 36, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def first_batch(source: Any) -> dict[str, Any]:
    spec = VisionClassificationSpec.from_preset("cifar10").replace(
        num_classes=len(SPECIES)
    )
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
    )
    with bundle.iter_ready() as batches:
        batch = next(iter(batches))
    return jax.tree.map(np.shape, batch)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args()

    rows = [
        {"image": png_bytes(i), "label": i % 2, "photographer": f"p{i % 3}"}
        for i in range(8)
    ]
    records = from_records(rows, dataset_name="pets", metadata_columns=["photographer"])
    print("from_records:", len(records), "records;", records.get_record_metadata(0))
    print("  batch:", first_batch(records))

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for i in range(8):
            folder = root / SPECIES[i % 2]
            folder.mkdir(exist_ok=True)
            (folder / f"{i}.png").write_bytes(png_bytes(i))

        paths = sorted(str(p.relative_to(root)) for p in root.rglob("*.png"))
        columns = from_columns(
            {"image": paths, "species": [p.split("/")[0] for p in paths]},
            path_columns=("image",),
            base_dir=root,
            dataset_name="pets",
        )
        # String labels must become integers before the spec sees them.
        labeled = project(
            columns,
            columns={"label": "species"},
            class_to_index={name: i for i, name in enumerate(SPECIES)},
        )
        print(
            "from_columns + project labels:",
            [int(labeled[i]["label"]) for i in range(len(labeled))],
        )
        print("  batch:", first_batch(labeled))


if __name__ == "__main__":
    main()
