"""Shared pytest fixtures for v2 pure-NumPy/JAX acoustic tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import wave

import numpy as np
import pytest


def _write_wav(path: Path, data: Any, sample_rate: int = 16000) -> Path:
    samples = np.asarray(data, dtype=np.int16)
    if samples.ndim == 1:
        channels = 1
    elif samples.ndim == 2:
        channels = samples.shape[1]
    else:
        raise ValueError("WAV fixture data must be rank 1 or 2")

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return path


class SyntheticAcousticRecordSource:
    """Picklable deterministic in-memory acoustic ``RecordSource`` for unit tests."""

    def __init__(
        self,
        *,
        sample_rate: int,
        num_examples: int = 3,
        duration: float = 1.0,
    ) -> None:
        self._sample_rate = int(sample_rate)
        self._num_examples = int(num_examples)
        self._num_samples = max(int(round(self._sample_rate * float(duration))), 1)

    def __len__(self) -> int:
        return self._num_examples

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        if index < 0 or index >= self._num_examples:
            raise IndexError(index)
        return {
            "device_id": np.int32(index),
            "device_name": f"mic-{index}",
            "example_id": f"synth-{index}",
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        meta = dict(self.get_record_metadata(index))
        waveform = np.linspace(-0.75, 0.75, self._num_samples, dtype=np.float32)[
            :, None
        ]
        return {
            "waveform": waveform,
            "sample_rate": np.int32(self._sample_rate),
            "label": np.int64(index),
            "metadata": meta,
        }

    def source_digest(self) -> str:
        return (
            f"synthetic_acoustic:{self._sample_rate}:{self._num_samples}:"
            f"{self._num_examples}"
        )


@pytest.fixture
def write_wav_file():
    return _write_wav


@pytest.fixture
def make_synthetic_acoustic_source():
    """Build a tiny canonical picklable acoustic ``RecordSource``."""

    def factory(
        *,
        sample_rate: int,
        num_examples: int = 3,
        duration: float = 1.0,
    ) -> SyntheticAcousticRecordSource:
        return SyntheticAcousticRecordSource(
            sample_rate=sample_rate,
            num_examples=num_examples,
            duration=duration,
        )

    return factory


@pytest.fixture
def make_synthetic_acoustic_ds(make_synthetic_acoustic_source):
    """Compatibility alias returning a picklable synthetic acoustic ``RecordSource``."""
    return make_synthetic_acoustic_source


def pytest_collection_modifyitems(items):
    acoustic = pytest.mark.acoustic
    for item in items:
        item.add_marker(acoustic)
