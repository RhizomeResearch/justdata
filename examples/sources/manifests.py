"""Read CSV, TSV, and JSONL manifests with ``from_manifest``.

Three small manifests over synthetic files show the common shapes:

- CSV with arbitrary column names, string labels mapped by ``class_to_index``, extra
  metadata columns, and ``start_time``/``end_time`` windows the audio decoder seeks to.
- TSV split on a ``fold`` column (ESC-50 and UrbanSound8K style): ``split_column="fold"``
  plus ``split="1"`` selects one fold; several folds concatenate as a list of sources.
- JSONL with list labels for multi-label tagging (AudioSet style), turned into multi-hot
  targets by the preset's ``LabelTransformConfig``.

Path columns resolve against ``base_dir`` (default: the manifest's directory) and may
not escape it. Runs offline; pass ``--work-dir`` to keep the generated files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import soundfile as sf

import justdata
from justdata.acoustic import AudioPreset, LabelTransformConfig
from justdata.core import LoaderOptions
from justdata.sources import from_manifest

SAMPLE_RATE = 16000
CLASSES = ("dog", "rain", "siren", "speech")


def write_clips(audio_dir: Path, count: int) -> list[str]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    names = []
    for i in range(count):
        clip = 0.1 * rng.standard_normal(2 * SAMPLE_RATE).astype(np.float32)
        name = f"clip_{i:02d}.wav"
        sf.write(audio_dir / name, clip, SAMPLE_RATE)
        names.append(f"audio/{name}")
    return names


def first_batch(source: Any, spec: AudioPreset, batch_size: int) -> dict[str, Any]:
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=batch_size, mode="eval", num_workers=0
        ),
    )
    with bundle.iter_ready() as batches:
        return next(iter(batches))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()

    spec = AudioPreset.from_preset("audio_default_16k_waveform")
    with tempfile.TemporaryDirectory() as scratch:
        root = args.work_dir or Path(scratch)
        paths = write_clips(root / "audio", 8)

        # CSV: custom column names, string labels, metadata, and seek windows.
        csv_path = root / "clips.csv"
        lines = ["file,category,recorder,split,start_time,end_time"]
        for i, path in enumerate(paths):
            split = "train" if i < 6 else "test"
            window = "0.5,1.5" if i % 2 else ","
            lines.append(f"{path},{CLASSES[i % 4]},rec{i % 2},{split},{window}")
        csv_path.write_text("\n".join(lines) + "\n")
        train = from_manifest(
            csv_path,
            split="train",
            columns={"path": "file", "label": "category"},
            class_to_index={name: i for i, name in enumerate(CLASSES)},
            metadata_columns=["recorder"],
        )
        print(f"CSV train: {len(train)} records; record 1 =", train[1])
        batch = first_batch(train, spec, batch_size=4)
        print("  labels:", batch["label"], "waveform:", batch["waveform"].shape)

        # TSV: folds instead of named splits.
        tsv_path = root / "folds.tsv"
        rows = ["filename\tfold\ttarget"]
        rows += [f"{path}\t{1 + i % 4}\t{i % 4}" for i, path in enumerate(paths)]
        tsv_path.write_text("\n".join(rows) + "\n")
        train_folds = [
            from_manifest(
                tsv_path,
                split_column="fold",
                split=str(fold),
                columns={"path": "filename", "label": "target"},
            )
            for fold in (1, 2, 3)
        ]
        print("TSV folds 1-3:", [len(fold) for fold in train_folds], "records")
        batch = first_batch(train_folds, spec, batch_size=4)
        print("  labels:", batch["label"])

        # JSONL: multi-label lists, no split column.
        jsonl_path = root / "tags.jsonl"
        with jsonl_path.open("w") as handle:
            for i, path in enumerate(paths):
                labels = sorted({i % 4, (i * 3 + 1) % 4})
                handle.write(json.dumps({"path": path, "labels": labels}) + "\n")
        tags = from_manifest(jsonl_path, split_column=None, columns={"label": "labels"})
        print(f"JSONL: {len(tags)} records; record 0 label =", tags[0]["label"])
        multi_label = spec.replace(
            label_transform=LabelTransformConfig(
                mode="multi_hot", num_classes=len(CLASSES)
            )
        )
        batch = first_batch(tags, multi_label, batch_size=4)
        print("  multi-hot labels:\n", batch["label"])


if __name__ == "__main__":
    main()
