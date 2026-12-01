"""JAX-, TensorFlow-, and SciPy-free acoustic RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing one catalog adapter (for example
``justdata.acoustic.host.sources.hf`` in an ``[hf]``-only environment) never pulls
optional extras (``soundfile``, ``soxr``, ``av``, ``torch``, or ``torchcodec``)
into ``sys.modules``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from justdata._lazy import bind_lazy_exports
from justdata.core.sources import source_cache_dir

if TYPE_CHECKING:
    from justdata.acoustic.host.sources._dcase import DCASE_CLASSES
    from justdata.acoustic.host.sources.dcase2025 import (
        DCASE2025RecordSource,
        DCASE2025Task1Adapter,
        SplitLeakageError,
        allow_stats_on_split,
        assert_stats_allowed,
        dcase2025_task1_adapter,
        known_train_devices,
        load_dcase2025_task1_splits,
        parse_city_from_row,
        parse_device_from_row,
        parse_scene_from_row,
        parse_source_recording_id,
        real_devices,
        simulated_devices,
    )
    from justdata.acoustic.host.sources.hf import (
        HFAudioRecordSource,
        load_huggingface_audio_splits,
    )
    from justdata.acoustic.host.sources.local import (
        LocalAudioRecordSource,
        load_local_audio_manifest_splits,
    )


_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "_dcase": ("DCASE_CLASSES",),
    "dcase2025": (
        "DCASE2025RecordSource",
        "DCASE2025Task1Adapter",
        "SplitLeakageError",
        "allow_stats_on_split",
        "assert_stats_allowed",
        "dcase2025_task1_adapter",
        "known_train_devices",
        "load_dcase2025_task1_splits",
        "parse_city_from_row",
        "parse_device_from_row",
        "parse_scene_from_row",
        "parse_source_recording_id",
        "real_devices",
        "simulated_devices",
    ),
    "hf": ("HFAudioRecordSource", "load_huggingface_audio_splits"),
    "local": ("LocalAudioRecordSource", "load_local_audio_manifest_splits"),
}

__all__ = [
    "DCASE_CLASSES",
    "DCASE2025RecordSource",
    "DCASE2025Task1Adapter",
    "HFAudioRecordSource",
    "LocalAudioRecordSource",
    "SplitLeakageError",
    "allow_stats_on_split",
    "assert_stats_allowed",
    "dcase2025_task1_adapter",
    "known_train_devices",
    "load_dcase2025_task1_splits",
    "load_huggingface_audio_splits",
    "load_local_audio_manifest_splits",
    "parse_city_from_row",
    "parse_device_from_row",
    "parse_scene_from_row",
    "parse_source_recording_id",
    "real_devices",
    "simulated_devices",
    "source_cache_dir",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
