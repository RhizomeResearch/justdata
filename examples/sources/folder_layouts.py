"""Index image and audio directory trees with ``from_folder``.

The script writes a tiny synthetic tree, then shows the two layouts ``from_folder``
understands:

- ``class_folders``: ``<root>/<split>/<class>/<file>`` emits ``path`` and an ``int64``
  ``label``. With ``split=`` set, class indices come from the sorted union of class
  directories across sibling splits (``classes=`` pins them instead).
- ``unlabeled``: ``<root>/<file>`` emits ``path`` only; pair it with
  ``VisionClassificationSpec(labeled=False)`` for embeddings or pseudo-labels.

The same builder indexes audio trees for ``AudioPreset`` pipelines. Runs offline;
pass ``--work-dir`` to keep the generated files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image
import soundfile as sf

import justdata
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions
from justdata.sources import from_folder
import justdata.vision  # noqa: F401 - registers vision presets
from justdata.vision import VisionClassificationSpec

IMAGE_CLASSES = ("cat", "dog", "fox")
AUDIO_CLASSES = ("bird", "siren")


def write_trees(root: Path) -> None:
    rng = np.random.default_rng(0)
    for split, per_class in (("train", 4), ("val", 2)):
        for name in IMAGE_CLASSES:
            if split == "val" and name == "fox":
                continue  # val lacks a class: indices still match train
            folder = root / "images" / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                pixels = rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{name}_{i}.png")
    flat = root / "unlabeled"
    flat.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        pixels = rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(flat / f"frame_{i:03d}.jpg")
    for index, name in enumerate(AUDIO_CLASSES):
        folder = root / "audio" / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            t = np.arange(16000) / 16000
            tone = 0.3 * np.sin(2 * np.pi * (440 * (index + 1) + 50 * i) * t)
            sf.write(folder / f"{name}_{i}.wav", tone.astype(np.float32), 16000)


def first_batch(source: Any, spec: Any, batch_size: int) -> dict[str, Any]:
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=batch_size, mode="eval", num_workers=0
        ),
    )
    with bundle.iter_ready() as batches:
        return next(iter(batches))


def describe(title: str, source: Any) -> None:
    print(f"\n== {title}: {len(source)} records")
    print("  record 0 keys:", sorted(source[0]))
    print("  metadata 0:   ", source.get_record_metadata(0))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as scratch:
        root = args.work_dir or Path(scratch)
        write_trees(root)

        train = from_folder(root / "images", split="train")
        val = from_folder(root / "images", split="val")
        describe("class folders, split='train'", train)
        describe("class folders, split='val' (no 'fox' dir, same indices)", val)
        pinned = from_folder(
            root / "images", split="val", classes=("cat", "dog", "fox", "wolf")
        )
        mapping = {
            meta["class_name"]: meta["class_index"]
            for meta in map(pinned.get_record_metadata, range(len(pinned)))
        }
        print("  classes= pins the indices:", mapping)

        spec = VisionClassificationSpec.from_preset("cifar10").replace(
            num_classes=len(IMAGE_CLASSES)
        )
        batch = first_batch(train, spec, batch_size=4)
        print("  batch:", {k: v.shape for k, v in batch.items() if k != "metadata"})

        unlabeled = from_folder(root / "unlabeled", layout="unlabeled")
        describe("unlabeled", unlabeled)
        spec = VisionClassificationSpec.from_preset("cifar10").replace(labeled=False)
        batch = first_batch(unlabeled, spec, batch_size=4)
        print("  batch:", {k: v.shape for k, v in batch.items() if k != "metadata"})

        audio = from_folder(root / "audio", extensions=(".wav",))
        describe("audio class folders", audio)
        batch = first_batch(
            audio, AudioPreset.from_preset("audio_default_16k_waveform"), batch_size=2
        )
        print("  batch:", {k: v.shape for k, v in batch.items() if k != "metadata"})


if __name__ == "__main__":
    main()
