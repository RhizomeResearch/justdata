import numpy as np
import tensorflow as tf


def _tree_all_equal(left, right) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _tree_all_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _tree_all_equal(l_val, r_val) for l_val, r_val in zip(left, right)
        )

    if hasattr(left, "numpy"):
        left = left.numpy()
    if hasattr(right, "numpy"):
        right = right.numpy()
    return np.array_equal(np.asarray(left), np.asarray(right))


def assert_same_seed_same_output(transform, input_value):
    seed = tf.constant([123, 7], dtype=tf.int32)

    first = transform(input_value, seed=seed, is_training=True)
    second = transform(input_value, seed=seed, is_training=True)

    assert _tree_all_equal(first, second)


def assert_different_seed_can_change_output(transform, input_value):
    baseline = transform(
        input_value,
        seed=tf.constant([123, 7], dtype=tf.int32),
        is_training=True,
    )

    for offset in range(1, 12):
        changed = transform(
            input_value,
            seed=tf.constant([123 + offset * 97, 7 + offset * 31], dtype=tf.int32),
            is_training=True,
        )
        if not _tree_all_equal(baseline, changed):
            return

    raise AssertionError(
        "different stateless seeds did not change the transform output"
    )


def assert_eval_disables_transform(transform, input_value):
    result = transform(
        input_value,
        seed=tf.constant([123, 7], dtype=tf.int32),
        is_training=False,
    )

    assert _tree_all_equal(result, input_value)


# ---------------------------------------------------------------------------
# v2.0 pure-NumPy / JAX seed-contract helpers
# ---------------------------------------------------------------------------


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

    key = jax.random.key(seed)
    first = stage(batch, key)
    second = stage(batch, key)
    assert v2_trees_all_equal(first, second)


def assert_device_stage_different_key_changes_output(
    stage,
    batch,
    *,
    seed: int = 123,
    attempts: int = 12,
):
    import jax

    baseline = stage(batch, jax.random.key(seed))
    for offset in range(1, attempts + 1):
        changed = stage(batch, jax.random.key(seed + offset * 97))
        if not v2_trees_all_equal(baseline, changed):
            return
    raise AssertionError("different JAX keys did not change DeviceStage output")
