"""JAX-, TensorFlow-, and SciPy-free acoustic RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing one catalog adapter (for example
``justdata.acoustic.host.sources.hf`` in an ``[hf]``-only environment) never pulls
optional extras (``soundfile``, ``soxr``, ``av``, ``torch``, or ``torchcodec``)
into ``sys.modules``.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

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


def source_cache_dir(
    data_dir: str | os.PathLike[str] | None,
    *parts: str,
) -> Path:
    """Resolve the uniform per-source cache directory under ``data_dir`` or ``~/.cache/justdata``."""
    root = (
        Path(data_dir).expanduser()
        if data_dir is not None
        else Path.home() / ".cache" / "justdata"
    )
    return root.joinpath(*parts)


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DCASE_CLASSES": ("justdata.acoustic.host.sources._dcase", "DCASE_CLASSES"),
    "DCASE2025RecordSource": (
        "justdata.acoustic.host.sources.dcase2025",
        "DCASE2025RecordSource",
    ),
    "DCASE2025Task1Adapter": (
        "justdata.acoustic.host.sources.dcase2025",
        "DCASE2025Task1Adapter",
    ),
    "HFAudioRecordSource": (
        "justdata.acoustic.host.sources.hf",
        "HFAudioRecordSource",
    ),
    "LocalAudioRecordSource": (
        "justdata.acoustic.host.sources.local",
        "LocalAudioRecordSource",
    ),
    "SplitLeakageError": (
        "justdata.acoustic.host.sources.dcase2025",
        "SplitLeakageError",
    ),
    "allow_stats_on_split": (
        "justdata.acoustic.host.sources.dcase2025",
        "allow_stats_on_split",
    ),
    "assert_stats_allowed": (
        "justdata.acoustic.host.sources.dcase2025",
        "assert_stats_allowed",
    ),
    "dcase2025_task1_adapter": (
        "justdata.acoustic.host.sources.dcase2025",
        "dcase2025_task1_adapter",
    ),
    "known_train_devices": (
        "justdata.acoustic.host.sources.dcase2025",
        "known_train_devices",
    ),
    "load_dcase2025_task1_splits": (
        "justdata.acoustic.host.sources.dcase2025",
        "load_dcase2025_task1_splits",
    ),
    "load_huggingface_audio_splits": (
        "justdata.acoustic.host.sources.hf",
        "load_huggingface_audio_splits",
    ),
    "load_local_audio_manifest_splits": (
        "justdata.acoustic.host.sources.local",
        "load_local_audio_manifest_splits",
    ),
    "parse_city_from_row": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_city_from_row",
    ),
    "parse_device_from_row": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_device_from_row",
    ),
    "parse_scene_from_row": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_scene_from_row",
    ),
    "parse_source_recording_id": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_source_recording_id",
    ),
    "real_devices": ("justdata.acoustic.host.sources.dcase2025", "real_devices"),
    "simulated_devices": (
        "justdata.acoustic.host.sources.dcase2025",
        "simulated_devices",
    ),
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


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
