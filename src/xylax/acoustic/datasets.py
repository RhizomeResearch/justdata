"""Acoustic dataset metadata, local release builders, and URI registrations (JAX-free).

Registers the modality-neutral ``hf:`` and ``tfds:`` catalogs from
``xylax.sources.uris`` and lazily exports the ``from_dcase2025`` builder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.core.registry import DATASET_REGISTRY, DatasetInfo
from xylax.sources.uris import register_builtin_uri_loaders

if TYPE_CHECKING:
    from xylax.acoustic.host.sources.dcase2025 import from_dcase2025

__getattr__, __dir__ = bind_lazy_exports(
    "xylax.acoustic",
    globals(),
    submodule_exports={"host.sources.dcase2025": ("from_dcase2025",)},
)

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
        builder=f"{__name__}.from_dcase2025",
    ),
)

for _info in _ACOUSTIC_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)


register_builtin_uri_loaders()


__all__ = [
    "AUDIO_CLASSIFICATION_MULTI_LABEL",
    "AUDIO_CLASSIFICATION_SINGLE_LABEL",
    "AUDIO_EVENT_DETECTION",
    "AUDIO_RETRIEVAL",
    "AUDIO_SELF_SUPERVISED",
    "AUDIO_TEXT_PAIR",
    "from_dcase2025",
]
