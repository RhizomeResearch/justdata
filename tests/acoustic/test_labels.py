import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.configs import LabelTransformConfig
from justdata.acoustic.device.labels import (
    PrepareAudioLabelsOp,
    mix_labels,
    prepare_labels_for_mixing,
    smooth_labels,
    transform_audio_labels,
)


def test_label_index():
    op = PrepareAudioLabelsOp.from_config(LabelTransformConfig(mode="index"))
    out = op({"label": jnp.asarray([3, 1], dtype=jnp.int32)})

    assert out["label"].dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(out["label"]), [3, 1])


def test_label_one_hot():
    out = transform_audio_labels(
        jnp.asarray([2], dtype=jnp.int32),
        mode="one_hot",
        num_classes=4,
    )

    np.testing.assert_array_equal(np.asarray(out), [[0.0, 0.0, 1.0, 0.0]])


def test_label_one_hot_smoothing():
    out = transform_audio_labels(
        jnp.asarray([1], dtype=jnp.int32),
        mode="one_hot",
        num_classes=4,
        smoothing=0.2,
    )

    np.testing.assert_allclose(np.asarray(out), [[0.05, 0.85, 0.05, 0.05]], atol=1e-6)


def test_label_multi_hot_from_indices_with_sentinel():
    # Padded index rows use -1 sentinels for variable-length multi-label sets.
    indices = jnp.asarray([[1, 3, -1], [0, -1, -1]], dtype=jnp.int32)
    out = transform_audio_labels(indices, mode="multi_hot", num_classes=5)

    np.testing.assert_array_equal(
        np.asarray(out),
        [
            [0.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )


def test_label_multi_hot_from_indices_same_length_as_classes():
    out = transform_audio_labels(
        jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        mode="multi_hot",
        num_classes=3,
    )

    np.testing.assert_array_equal(np.asarray(out), [[1.0, 1.0, 1.0]])


def test_label_multi_hot_from_dense():
    out = transform_audio_labels(
        jnp.asarray([[0, 1, 0, 1]], dtype=jnp.int32),
        mode="multi_hot",
        num_classes=4,
    )

    np.testing.assert_array_equal(np.asarray(out), [[0.0, 1.0, 0.0, 1.0]])


def test_label_multi_hot_decides_dense_or_indices_per_row():
    # A dense row must not be reinterpreted as indices because of its batch mates.
    out = transform_audio_labels(
        jnp.asarray([[0, 1, 1, 0], [2, 3, -1, -1]], dtype=jnp.int32),
        mode="multi_hot",
        num_classes=4,
    )
    alone = transform_audio_labels(
        jnp.asarray([[0, 1, 1, 0]], dtype=jnp.int32),
        mode="multi_hot",
        num_classes=4,
    )

    np.testing.assert_array_equal(
        np.asarray(out),
        [
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
    )
    np.testing.assert_array_equal(np.asarray(out)[0], np.asarray(alone)[0])


def test_label_text_passthrough():
    op = PrepareAudioLabelsOp.from_config(LabelTransformConfig(mode="text"))
    batch = {"label": ["engine idling"]}

    out = op(batch)

    assert out["label"] == ["engine idling"]


def test_event_frames_prepared_as_float32():
    frames = np.zeros((2, 6, 2), dtype=np.int32)
    frames[0, 2:4, 1] = 1
    out = transform_audio_labels(jnp.asarray(frames), mode="event_frames")

    assert out.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(out), frames.astype(np.float32))


def test_hard_label_retained_in_metadata_and_padded_rows_zeroed():
    op = PrepareAudioLabelsOp.from_config(
        LabelTransformConfig(
            mode="one_hot",
            num_classes=3,
            smoothing=0.3,
            keep_hard_label_in_metadata=True,
        ),
        apply_smoothing=False,
    )
    batch = {
        "label": jnp.asarray([1, 0], dtype=jnp.int32),
        "padding_mask": jnp.asarray([True, False], dtype=jnp.bool_),
    }

    out = jax.jit(op)(batch)

    np.testing.assert_array_equal(np.asarray(out["metadata"]["hard_label"]), [1, 0])
    np.testing.assert_array_equal(
        np.asarray(out["label"]),
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
    )


def test_soft_labels_allowed_without_recording_hard_label():
    op = PrepareAudioLabelsOp.from_config(
        LabelTransformConfig(mode="one_hot", num_classes=3)
    )
    soft = jnp.asarray([[0.2, 0.7, 0.1]], dtype=jnp.float32)

    out = op({"label": soft})

    np.testing.assert_allclose(np.asarray(out["label"]), [[0.2, 0.7, 0.1]])
    assert "metadata" not in out


def test_mix_labels_and_smooth_labels_contracts():
    lhs = jnp.asarray([0, 2], dtype=jnp.int32)
    rhs = jnp.asarray([1, 3], dtype=jnp.int32)

    mixed = mix_labels(
        lhs,
        rhs,
        jnp.asarray([0.25, 0.75], dtype=jnp.float32),
        label_mode="single_label",
        num_classes=4,
    )
    smoothed = smooth_labels(lhs, num_classes=4, label_smoothing=0.2, one_hot=True)
    bce_union = mix_labels(
        lhs, rhs, 0.5, label_mode="single_label", num_classes=4, bce_target=True
    )

    np.testing.assert_allclose(
        np.asarray(mixed),
        [[0.25, 0.75, 0.0, 0.0], [0.0, 0.0, 0.75, 0.25]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(smoothed)[0], [0.85, 0.05, 0.05, 0.05], atol=1e-6
    )
    np.testing.assert_array_equal(
        np.asarray(bce_union),
        [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]],
    )
    with pytest.raises(ValueError, match="num_classes"):
        prepare_labels_for_mixing(lhs, label_mode="single_label")
