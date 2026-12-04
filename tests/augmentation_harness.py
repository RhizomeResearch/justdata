"""Pure-NumPy and JAX seed-contract test helpers."""

from __future__ import annotations

import numpy as np


def v2_trees_all_equal(left, right) -> bool:
    """Compare nested dicts/sequences of NumPy/JAX arrays and scalars bit-exactly."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            v2_trees_all_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            v2_trees_all_equal(l_val, r_val) for l_val, r_val in zip(left, right)
        )
    return np.array_equal(np.asarray(left), np.asarray(right))


def assert_host_transform_same_rng_same_output(transform, sample, *, seed: int = 123):
    first = transform(sample, np.random.Generator(np.random.PCG64(seed)))
    second = transform(sample, np.random.Generator(np.random.PCG64(seed)))
    assert v2_trees_all_equal(first, second)


def assert_host_transform_different_rng_changes_output(
    transform,
    sample,
    *,
    seed: int = 123,
    attempts: int = 12,
):
    baseline = transform(sample, np.random.Generator(np.random.PCG64(seed)))
    for offset in range(1, attempts + 1):
        changed = transform(
            sample,
            np.random.Generator(np.random.PCG64(seed + offset * 97)),
        )
        if not v2_trees_all_equal(baseline, changed):
            return
    raise AssertionError("different PCG64 seeds did not change HostTransform output")


def assert_device_stage_same_key_same_output(stage, batch, *, seed: int = 123):
    import jax

    # Jitted like production device transforms; eager op-by-op dispatch compiles every primitive.
    run = jax.jit(stage)
    key = jax.random.key(seed)
    first = run(batch, key)
    second = run(batch, key)
    assert v2_trees_all_equal(first, second)


def assert_device_stage_different_key_changes_output(
    stage,
    batch,
    *,
    seed: int = 123,
    attempts: int = 12,
):
    import jax

    run = jax.jit(stage)
    baseline = run(batch, jax.random.key(seed))
    for offset in range(1, attempts + 1):
        changed = run(batch, jax.random.key(seed + offset * 97))
        if not v2_trees_all_equal(baseline, changed):
            return
    raise AssertionError("different JAX keys did not change DeviceStage output")
