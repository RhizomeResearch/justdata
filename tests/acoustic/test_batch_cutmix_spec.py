import jax
import jax.numpy as jnp
import numpy as np

from xylax.acoustic.device.augment.batch import audio_cutmix_spec


def _paired_spectrogram(time: int = 6, frequency: int = 5) -> jax.Array:
    return jnp.stack(
        [
            jnp.zeros((time, frequency), dtype=jnp.float32),
            jnp.ones((time, frequency), dtype=jnp.float32),
        ],
        axis=0,
    )


def test_cutmix_time_replaces_time_region():
    x = _paired_spectrogram()
    labels = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)

    mixed_x, _mixed_y = audio_cutmix_spec(
        x,
        labels,
        key=jax.random.key(11),
        alpha=1.0,
        prob=1.0,
        axes="time",
        label_mode="multi_label",
        layout="btf",
    )

    changed = np.asarray(mixed_x)[0] != np.asarray(x)[0]
    changed_time = np.any(changed, axis=1)

    assert changed_time.any()
    np.testing.assert_array_equal(
        changed,
        np.broadcast_to(changed_time[:, np.newaxis], changed.shape),
    )


def test_cutmix_frequency_replaces_frequency_region():
    x = _paired_spectrogram()
    labels = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)

    mixed_x, _mixed_y = audio_cutmix_spec(
        x,
        labels,
        key=jax.random.key(12),
        alpha=1.0,
        prob=1.0,
        axes="frequency",
        label_mode="multi_label",
        layout="btf",
    )

    changed = np.asarray(mixed_x)[0] != np.asarray(x)[0]
    changed_frequency = np.any(changed, axis=0)

    assert changed_frequency.any()
    np.testing.assert_array_equal(
        changed,
        np.broadcast_to(changed_frequency[np.newaxis, :], changed.shape),
    )


def test_cutmix_time_frequency_area_lambda():
    x = _paired_spectrogram(time=6, frequency=7)
    labels = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)

    mixed_x, mixed_y = audio_cutmix_spec(
        x,
        labels,
        key=jax.random.key(13),
        alpha=1.0,
        prob=1.0,
        axes="time_frequency",
        label_mode="multi_label",
        layout="btf",
    )

    replaced = np.count_nonzero(np.asarray(mixed_x)[0] == 1.0)
    total = int(np.prod(x.shape[1:]))
    expected_lambda = 1.0 - replaced / total

    np.testing.assert_allclose(
        np.asarray(mixed_y)[0], [expected_lambda, 1.0 - expected_lambda], atol=1e-6
    )


def test_cutmix_event_frame_splice_time_axis():
    x = _paired_spectrogram(time=5, frequency=4)
    labels = jnp.stack(
        [
            jnp.tile(jnp.asarray([[1.0, 0.0]], dtype=jnp.float32), (5, 1)),
            jnp.tile(jnp.asarray([[0.0, 1.0]], dtype=jnp.float32), (5, 1)),
        ],
        axis=0,
    )

    mixed_x, mixed_y = audio_cutmix_spec(
        x,
        labels,
        key=jax.random.key(14),
        alpha=1.0,
        prob=1.0,
        axes="time",
        label_mode="event_frames",
        layout="btf",
    )

    changed_time = np.any(np.asarray(mixed_x)[0] != np.asarray(x)[0], axis=1)
    expected = np.asarray(labels)[0].copy()
    expected[changed_time] = np.asarray(labels)[1, changed_time]

    np.testing.assert_allclose(np.asarray(mixed_y)[0], expected)
