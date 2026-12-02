import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.augment.patchout import (
    Patchout,
    _drop_axis,
    passt_patchout,
    structured_patchout_frequency,
    structured_patchout_time,
    unstructured_patchout,
)
from justdata.acoustic.schema import FEATURES, LABEL, METADATA
from justdata.jax.stages import DeviceStage


def _grid(time: int = 6, freq: int = 8, channels: int = 2) -> jax.Array:
    return jnp.arange(time * freq * channels, dtype=jnp.float32).reshape(
        (time, freq, channels)
    )


def test_patchout_structured_frequency_count():
    x = _grid()

    y = structured_patchout_frequency(x, n_freq_patches=3, key=jax.random.key(1))

    assert y.shape == (6, 5, 2)


def test_patchout_structured_time_count():
    x = _grid()

    y = structured_patchout_time(x, n_time_patches=2, key=jax.random.key(2))

    assert y.shape == (4, 8, 2)


def test_patchout_unstructured_count():
    x = _grid(time=4, freq=5, channels=3)

    y = unstructured_patchout(x, n_patches=6, key=jax.random.key(3))

    assert y.shape == (14, 3)


def test_patchout_same_key_deterministic_under_jit():
    x = _grid()
    fn = jax.jit(
        lambda arr, k: passt_patchout(
            arr,
            key=k,
            structured_frequency=3,
            structured_time=2,
        )
    )
    key = jax.random.key(4)

    first = fn(x, key)
    second = fn(x, key)

    assert first.shape == (4, 5, 2)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


def test_patchout_op_metadata_debug_and_padding_mask():
    batch = {
        FEATURES: jnp.stack([_grid(), _grid() + 100.0, _grid() + 200.0], axis=0),
        LABEL: jnp.asarray([2, 1, 0], dtype=jnp.int32),
        "padding_mask": jnp.asarray([True, True, False], dtype=jnp.bool_),
        METADATA: {
            "patch_grid": {
                "input_fdim": jnp.asarray([8, 8, 8], dtype=jnp.int32),
                "input_tdim": jnp.asarray([6, 6, 6], dtype=jnp.int32),
            },
        },
    }
    stage = DeviceStage(
        (
            Patchout(
                structured_frequency=2,
                structured_time=1,
                debug=True,
            ),
        )
    )

    result = jax.jit(stage)(batch, jax.random.key(5))

    np.testing.assert_array_equal(np.asarray(result[LABEL]), np.asarray(batch[LABEL]))
    np.testing.assert_array_equal(
        np.asarray(result[METADATA]["patch_grid"]["input_fdim"]),
        np.asarray(batch[METADATA]["patch_grid"]["input_fdim"]),
    )
    assert result[FEATURES].shape == (3, 5, 6, 2)
    assert result[METADATA]["patchout"]["structured_frequency"].shape == (3, 2)
    assert result[METADATA]["patchout"]["structured_time"].shape == (3, 1)
    assert result[METADATA]["patchout"]["unstructured"].shape == (3, 0)
    # Padded row (padding_mask=False) receives deterministic -1 dropped sentinels and leading slices.
    np.testing.assert_array_equal(
        np.asarray(result[METADATA]["patchout"]["structured_frequency"][2]),
        np.asarray([-1, -1], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(result[METADATA]["patchout"]["structured_time"][2]),
        np.asarray([-1], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(result[FEATURES][2]),
        np.asarray(batch[FEATURES][2, :5, :6, :]),
    )


def test_patchout_metadata_not_recorded_without_debug():
    batch = {
        FEATURES: _grid()[None, ...],
        LABEL: jnp.asarray([2], dtype=jnp.int32),
        METADATA: {"patch_grid": {"input_fdim": jnp.asarray([8], dtype=jnp.int32)}},
    }
    op = Patchout(structured_frequency=1, debug=False)

    result = jax.jit(op)(batch, jax.random.key(6))

    assert "patchout" not in result[METADATA]
    assert result[FEATURES].shape == (1, 6, 7, 2)


@pytest.mark.parametrize(
    ("size", "count"),
    [(0, 0), (8, -2), (8, 0), (8, 20), (128, 4), (512, 257), (512, 1000)],
)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("jitted", [False, True])
def test_drop_axis_matches_sorted_argsort_selection(size, count, axis, jitted):
    shape = (size, 3) if axis == 0 else (3, size)
    x = jnp.arange(size * 3, dtype=jnp.int32).reshape(shape)
    key = jax.random.key(31)

    clamped = min(max(count, 0), size)
    if clamped == 0:
        expected_dropped = np.zeros((0,), dtype=np.int32)
        expected = np.asarray(x)
    else:
        perm = np.asarray(
            jnp.argsort(jax.random.uniform(key, (size,), dtype=jnp.float32)).astype(
                jnp.int32
            )
        )
        expected_dropped = np.sort(perm[:clamped])
        kept = np.sort(perm[clamped:])
        expected = np.take(np.asarray(x), kept, axis=axis)

    fn = (
        jax.jit(lambda arr: _drop_axis(arr, axis=axis, count=count, key=key))
        if jitted
        else (lambda arr: _drop_axis(arr, axis=axis, count=count, key=key))
    )
    actual, actual_dropped = fn(x)

    np.testing.assert_array_equal(np.asarray(actual), expected)
    np.testing.assert_array_equal(np.asarray(actual_dropped), expected_dropped)
