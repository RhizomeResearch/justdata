"""Acoustic dataset metadata and RecordSource URI loader registrations (JAX-free).

Registers the domain ``dcase2025:`` / ``dcase2025_task1`` catalogs plus the
modality-neutral ``hf:`` and ``tfds:`` catalogs from ``xylax.sources.uris``.
"""

from __future__ import annotations

from collections.abc import Sequence
import os

from xylax.core.protocols import RecordSource
from xylax.core.registry import DATASET_REGISTRY, DatasetInfo
from xylax.core.sources import register_source_loader
from xylax.sources.uris import register_builtin_uri_loaders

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
        "esc50_32k_5s_logmel128",
    ),
    DatasetInfo(
        "urbansound8k",
        "acoustic",
        AUDIO_CLASSIFICATION_SINGLE_LABEL,
        "urbansound8k_32k_4s_logmel128",
    ),
    DatasetInfo(
        "speech_commands",
        "acoustic",
        AUDIO_CLASSIFICATION_SINGLE_LABEL,
        "speechcommands35_16k_1s_waveform",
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


register_builtin_uri_loaders()


@register_source_loader("dcase2025:")
@register_source_loader("dcase2025_task1")
def _load_dcase2025_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from xylax.acoustic.host.sources.dcase2025 import load_dcase2025_task1_splits

    return list(load_dcase2025_task1_splits(dataset_name, splits, data_dir=data_dir))


__all__ = [
    "AUDIO_CLASSIFICATION_MULTI_LABEL",
    "AUDIO_CLASSIFICATION_SINGLE_LABEL",
    "AUDIO_EVENT_DETECTION",
    "AUDIO_RETRIEVAL",
    "AUDIO_SELF_SUPERVISED",
    "AUDIO_TEXT_PAIR",
]
