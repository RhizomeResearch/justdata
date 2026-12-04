"""JAX-, TensorFlow-, and SciPy-free acoustic RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing the package never pulls optional
extras (``soundfile``, ``soxr``, ``av``, ``torch``, or ``torchcodec``) into
``sys.modules``. Generic local, Hugging Face, and TFDS sources live in
``justdata.sources``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from justdata._lazy import bind_lazy_exports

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
}

__all__ = [
    "DCASE_CLASSES",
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
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
