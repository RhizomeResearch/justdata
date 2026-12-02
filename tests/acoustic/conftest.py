"""Shared pytest fixtures for v2 pure-NumPy/JAX acoustic tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import io
import json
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


def _make_wav_bytes(samples: Any, *, sample_rate: int = 16000) -> bytes:
    """Encode an int sample count (zeros) or float/int16 samples into 16-bit PCM WAV bytes."""
    if isinstance(samples, int):
        pcm = np.zeros(samples, dtype="<i2")
    else:
        arr = np.asarray(samples)
        pcm = (
            (arr * 32767).astype("<i2")
            if np.issubdtype(arr.dtype, np.floating)
            else arr.astype("<i2")
        )
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def _write_local_manifest(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write a local audio manifest in ``.jsonl``, ``.tsv``/``.tab``, or ``.csv`` format."""
    if path.suffix == ".jsonl":
        body = "\n".join(json.dumps(dict(row)) for row in rows)
        path.write_text(f"\n{body}\n\n" if body else "", encoding="utf-8")
        return path
    resolved_fields = (
        list(fieldnames)
        if fieldnames is not None
        else (list(rows[0].keys()) if rows else [])
    )
    delimiter = "\t" if path.suffix in {".tsv", ".tab"} else ","
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=resolved_fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def write_wav_file():
    return _write_wav


@pytest.fixture
def make_wav_bytes():
    return _make_wav_bytes


@pytest.fixture
def write_local_manifest():
    return _write_local_manifest


_ACOUSTIC_DIR = Path(__file__).parent


def pytest_collection_modifyitems(items):
    # The hook receives every item in the session, not just this directory's.
    acoustic = pytest.mark.acoustic
    for item in items:
        if item.path.is_relative_to(_ACOUSTIC_DIR):
            item.add_marker(acoustic)
