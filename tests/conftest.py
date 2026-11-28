"""Shared pytest fixtures for v2 pure-NumPy/JAX tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rgb_image_uint8() -> np.ndarray:
    """32x32x3 uint8 RGB image with deterministic random pixel values."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)


@pytest.fixture
def rgb_batch_uint8() -> np.ndarray:
    """Batch of 4 32x32x3 uint8 RGB images."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)


@pytest.fixture
def classification_sample() -> dict[str, np.ndarray]:
    """Sample dict mimicking a vision classification dataset element."""
    rng = np.random.default_rng(0)
    return {
        "image": rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        "label": np.int64(3),
    }


@pytest.fixture
def make_v2_record_source():
    """Factory returning a deterministic picklable v2 ``InMemoryRecordSource``."""
    from loader_harness import make_synthetic_record_source

    return make_synthetic_record_source


@pytest.fixture
def make_v2_spec():
    """Factory returning a ``SyntheticV2Spec`` for v2 pipeline tests."""
    from loader_harness import SyntheticV2Spec

    return SyntheticV2Spec
