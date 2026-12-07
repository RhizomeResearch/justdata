"""Load popular audio datasets: one recipe per dataset.

Each recipe names the source (a catalog URI or a ``justdata.sources`` builder call), an
optional metadata pre-filter, and a preset. ``--list`` prints the table; ``--dataset
NAME`` loads one batch. Fold-based datasets (ESC-50, UrbanSound8K) take the fold number
as ``--split``. Hub datasets need the ``[hf]`` extra and download on first use;
``*_local`` recipes, AudioSet, and DCASE read a local copy passed with ``--root``.

Hub repository IDs and column names were checked against the Hub. The original
``google/speech_commands`` repository needs a dataset loading script, which
``datasets>=4`` no longer runs, so the Speech Commands recipe reads the parquet copy
``pollen-robotics/speech-commands-v0.02`` (CC BY 4.0, same splits).
See docs/datasets.md for download notes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import justdata
import justdata.acoustic  # noqa: F401 - registers presets and the dcase2025 URIs
from justdata.acoustic import AudioPreset, LabelTransformConfig
from justdata.core import LoaderOptions
from justdata.core.filters import MetadataFilter, filter_by_metadata
from justdata.sources import from_columns, from_hf, from_manifest

SPEECH_COMMANDS = (
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow",
    "forward", "four", "go", "happy", "house", "learn", "left", "marvin", "nine",
    "no", "off", "on", "one", "right", "seven", "sheila", "six", "stop", "three",
    "tree", "two", "up", "visual", "wow", "yes", "zero",
)  # fmt: skip

SourceAndFilter = tuple[Any, MetadataFilter | None]


@dataclass(frozen=True)
class Recipe:
    """How to build one dataset's source and spec."""

    # (args, split) -> (RecordSource or catalog URI, optional pre-filter).
    source: Callable[[argparse.Namespace, str], SourceAndFilter]
    preset: str
    splits: tuple[str, ...]
    data: str
    num_classes: int | None = None  # set for presets without their own label count


def need_root(args: argparse.Namespace) -> Path:
    if args.root is None:
        raise SystemExit("this dataset needs --root pointing at its local copy")
    return args.root


def speech_commands(args: argparse.Namespace, split: str) -> SourceAndFilter:
    source = from_hf(
        "pollen-robotics/speech-commands-v0.02",
        split=split,
        data_dir=args.data_dir,
        class_to_index={word: i for i, word in enumerate(SPEECH_COMMANDS)},
        metadata_columns=["speaker_id"],
    )
    return source, None


def esc50_hub(args: argparse.Namespace, fold: str) -> SourceAndFilter:
    # The Hub copy has one "train" split; "fold" (1-5) is a metadata column.
    source = from_hf(
        "ashraq/esc50",
        split="train",
        data_dir=args.data_dir,
        columns={"label": "target"},
        metadata_columns=["fold", "category"],
    )
    return source, filter_by_metadata(fold=int(fold))


def esc50_local(args: argparse.Namespace, fold: str) -> SourceAndFilter:
    root = need_root(args)  # ESC-50-master/ from github.com/karolpiczak/ESC-50
    source = from_manifest(
        root / "meta" / "esc50.csv",
        base_dir=root / "audio",
        split_column="fold",
        split=fold,
        columns={"path": "filename", "label": "target"},
        metadata_columns=["category"],
        dataset_name="esc50",
    )
    return source, None


def urbansound8k_hub(args: argparse.Namespace, fold: str) -> SourceAndFilter:
    source = from_hf(
        "danavery/urbansound8K",
        split="train",
        data_dir=args.data_dir,
        columns={"label": "classID"},
        metadata_columns=["fold", "class"],
    )
    return source, filter_by_metadata(fold=int(fold))


def urbansound8k_local(args: argparse.Namespace, fold: str) -> SourceAndFilter:
    # Paths are audio/fold<N>/<slice_file_name>: two CSV columns, so build the
    # path column in Python and hand the columns to from_columns.
    root = need_root(args)
    with (root / "metadata" / "UrbanSound8K.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["fold"] == fold]
    source = from_columns(
        {
            "path": [f"audio/fold{r['fold']}/{r['slice_file_name']}" for r in rows],
            "label": [int(r["classID"]) for r in rows],
            "class": [r["class"] for r in rows],
        },
        path_columns=("path",),
        base_dir=root,
        metadata_columns=["class"],
        dataset_name="urbansound8k",
        split=fold,
    )
    return source, None


def audioset(args: argparse.Namespace, split: str) -> SourceAndFilter:
    # One JSONL line per clip: {"path": "...", "labels": [0, 137], "split": "..."},
    # with integer label lists in the 527-class AudioSet ontology order.
    root = need_root(args)
    source = from_manifest(
        root / "audioset.jsonl",
        split=split,
        columns={"label": "labels"},
        dataset_name="audioset",
    )
    return source, None


def dcase2025(args: argparse.Namespace, split: str) -> SourceAndFilter:
    need_root(args)  # the dcase2025_task1 URI reads the manifest under --root
    return "dcase2025_task1", None


def librispeech_dummy(args: argparse.Namespace, split: str) -> SourceAndFilter:
    # 73 utterances (9 MB): a quick end-to-end check of the hf: audio route.
    return "hf:hf-internal-testing/librispeech_asr_dummy?config=clean", None


RECIPES: dict[str, Recipe] = {
    "speech_commands": Recipe(
        speech_commands,
        "ast_speechcommands_16k_1s_fbank128",
        ("train", "validation", "test"),
        "Hub, 3.3 GB",
    ),
    "esc50": Recipe(
        esc50_hub, "ast_esc50_16k_5s_fbank128", ("1", "2", "3", "4", "5"), "Hub, 773 MB"
    ),
    "esc50_local": Recipe(
        esc50_local,
        "ast_esc50_16k_5s_fbank128",
        ("1", "2", "3", "4", "5"),
        "manual: ESC-50-master/",
    ),
    "urbansound8k": Recipe(
        urbansound8k_hub,
        "audio_default_32k_logmel128",
        tuple(str(fold) for fold in range(1, 11)),
        "Hub, 7 GB",
        num_classes=10,
    ),
    "urbansound8k_local": Recipe(
        urbansound8k_local,
        "audio_default_32k_logmel128",
        tuple(str(fold) for fold in range(1, 11)),
        "manual: UrbanSound8K/",
        num_classes=10,
    ),
    "audioset": Recipe(
        audioset,
        "audioset_32k_10s_logmel128",
        ("balanced_train", "eval"),
        "manual: your clips + audioset.jsonl",
    ),
    "dcase2025": Recipe(
        dcase2025,
        "dcase2025_task1_efficientat_32k_1s",
        ("dev_train_25", "dev_test"),
        "manual: DCASE 2025 Task 1 dev set",
    ),
    "librispeech_dummy": Recipe(
        librispeech_dummy,
        "audio_default_16k_waveform",
        ("validation",),
        "Hub, 9 MB (no labels)",
    ),
}


def build(name: str, args: argparse.Namespace, split: str) -> Any:
    """Return the ``PipelineBundle`` for ``name``/``split``."""
    recipe = RECIPES[name]
    spec = AudioPreset.from_preset(recipe.preset)
    if recipe.num_classes is not None:
        spec = spec.replace(
            label_transform=LabelTransformConfig(
                mode="index", num_classes=recipe.num_classes
            )
        )
    source, pre_filter = recipe.source(args, split)
    is_uri = isinstance(source, str)
    return justdata.load(
        source,
        spec,
        # URIs name catalog datasets and need split=; RecordSources are one split.
        split=split if is_uri else None,
        data_dir=args.root if name == "dcase2025" else args.data_dir,
        pre_filter=pre_filter,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode=args.mode,
            num_workers=args.num_workers,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(RECIPES))
    parser.add_argument("--split", default=None, help="Default: the first split.")
    parser.add_argument("--list", action="store_true", help="Print the recipes.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="eval")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.list or args.dataset is None:
        for name, recipe in RECIPES.items():
            print(
                f"{name:19s} preset={recipe.preset:36s} "
                f"splits={','.join(recipe.splits):26s} {recipe.data}"
            )
        return
    split = args.split or RECIPES[args.dataset].splits[0]
    bundle = build(args.dataset, args, split)
    with bundle.iter_ready() as batches:
        batch = next(iter(batches))
    label = batch.get("label")
    print(
        f"{args.dataset}/{split}: {bundle.cardinality} batches; "
        f"features {tuple(batch['features'].shape) if 'features' in batch else None} "
        f"waveform {tuple(batch['waveform'].shape)} "
        f"label {None if label is None else tuple(label.shape)}"
    )


if __name__ == "__main__":
    main()
