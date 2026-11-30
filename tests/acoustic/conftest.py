"""Shared pytest fixtures for v2 pure-NumPy/JAX acoustic tests."""

from __future__ import annotations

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


@pytest.fixture
def write_wav_file():
    return _write_wav


_ACOUSTIC_DIR = Path(__file__).parent


def pytest_collection_modifyitems(items):
    # The hook receives every item in the session, not just this directory's.
    acoustic = pytest.mark.acoustic
    for item in items:
        if item.path.is_relative_to(_ACOUSTIC_DIR):
            item.add_marker(acoustic)
