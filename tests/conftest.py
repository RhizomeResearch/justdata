"""Shared pytest fixtures for v2 pure-NumPy/JAX tests."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

import numpy as np
import pytest

# LLVM code generation dominates XLA CPU compile time on the small programs tests
# build, and tests check results rather than generated-code speed. XLA reads
# XLA_FLAGS once at backend initialization; subprocess tests inherit it.
_FAST_XLA_CPU_FLAGS = (
    "--xla_backend_optimization_level=0",
    "--xla_llvm_disable_expensive_passes=true",
)
_xla_flags = os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = " ".join(
    [
        _xla_flags,
        *(
            flag
            for flag in _FAST_XLA_CPU_FLAGS
            if flag.split("=", 1)[0] not in _xla_flags
        ),
    ]
).strip()

# Many tests compile identical programs (shared presets, synthetic specs). A
# session-scoped persistent cache turns repeats into cache hits; subprocess tests
# inherit the directory, and an explicitly configured cache is left alone.
if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
    _jax_cache_dir = tempfile.mkdtemp(prefix="justdata-test-jax-cache-")
    atexit.register(shutil.rmtree, _jax_cache_dir, ignore_errors=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = _jax_cache_dir
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")

# huggingface_hub reads HF_HOME once, at import, and collection imports `datasets`
# (tests/sources/test_hf_source.py), so a fixture would set it too late. The live
# tests count this directory against their cache cap; offline tests never touch the
# user's Hub cache.
_hf_home = tempfile.mkdtemp(prefix="justdata-test-hf-home-")
atexit.register(shutil.rmtree, _hf_home, ignore_errors=True)
os.environ["HF_HOME"] = _hf_home


@pytest.fixture
def classification_sample() -> dict[str, np.ndarray]:
    """Sample dict mimicking a vision classification dataset element."""
    rng = np.random.default_rng(0)
    return {
        "image": rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        "label": np.int64(3),
    }
