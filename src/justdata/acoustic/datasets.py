"""Acoustic dataset metadata and RecordSource URI loader registrations (JAX-free)."""

from __future__ import annotations

from collections.abc import Sequence
import os

from justdata.core.protocols import RecordSource
from justdata.core.registry import DATASET_REGISTRY, DatasetInfo
from justdata.core.sources import register_source_loader, split_uri_options

AUDIO_CLASSIFICATION_SINGLE_LABEL = "audio_classification_single_label"
AUDIO_CLASSIFICATION_MULTI_LABEL = "audio_classification_multi_label"
AUDIO_EVENT_DETECTION = "audio_event_detection"
AUDIO_RETRIEVAL = "audio_retrieval"
AUDIO_TEXT_PAIR = "audio_text_pair"
AUDIO_SELF_SUPERVISED = "audio_self_supervised"

_ACOUSTIC_DATASETS: tuple[DatasetInfo, ...] = (
    DatasetInfo(
        "esc50",
        "acoustic",
        AUDIO_CLASSIFICATION_SINGLE_LABEL,
        "audio_default_32k_logmel128",
    ),
    DatasetInfo(
        "speech_commands",
        "acoustic",
        AUDIO_CLASSIFICATION_SINGLE_LABEL,
        "audio_default_16k_waveform",
    ),
    DatasetInfo(
        "audioset",
        "acoustic",
        AUDIO_CLASSIFICATION_MULTI_LABEL,
        "audioset_32k_10s_logmel128",
    ),
    DatasetInfo(
        "dcase2025_task1",
        "acoustic",
        AUDIO_CLASSIFICATION_SINGLE_LABEL,
        "dcase2025_task1_native_44k_1s",
    ),
)

for _info in _ACOUSTIC_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)


_HF_AUDIO_URI_OPTIONS = ("audio_column", "label_column")


@register_source_loader("hf_audio:")
def _load_hf_audio_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.acoustic.host.sources.hf import load_huggingface_audio_splits

    name, options = split_uri_options(
        dataset_name, "hf_audio:", allowed=_HF_AUDIO_URI_OPTIONS
    )
    return list(
        load_huggingface_audio_splits(
            f"hf_audio:{name}",
            splits,
            data_dir=data_dir,
            audio_column=options.get("audio_column", "audio"),
            label_column=options.get("label_column", "label"),
        )
    )


@register_source_loader("local_audio:")
def _load_local_audio_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.acoustic.host.sources.local import load_local_audio_manifest_splits

    return list(
        load_local_audio_manifest_splits(dataset_name, splits, data_dir=data_dir)
    )


@register_source_loader("dcase2025:")
@register_source_loader("dcase2025_task1")
def _load_dcase2025_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.acoustic.host.sources.dcase2025 import load_dcase2025_task1_splits

    return list(load_dcase2025_task1_splits(dataset_name, splits, data_dir=data_dir))


__all__ = [
    "AUDIO_CLASSIFICATION_MULTI_LABEL",
    "AUDIO_CLASSIFICATION_SINGLE_LABEL",
    "AUDIO_EVENT_DETECTION",
    "AUDIO_RETRIEVAL",
    "AUDIO_SELF_SUPERVISED",
    "AUDIO_TEXT_PAIR",
]
