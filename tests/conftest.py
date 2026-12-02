"""Shared pytest fixtures for v2 pure-NumPy/JAX tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def classification_sample() -> dict[str, np.ndarray]:
    """Sample dict mimicking a vision classification dataset element."""
    rng = np.random.default_rng(0)
    return {
        "image": rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        "label": np.int64(3),
    }
