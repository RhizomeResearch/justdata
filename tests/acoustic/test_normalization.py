import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.configs import FeatureNormConfig
from justdata.acoustic.device.normalization import (
    FeatureNormalizationOp,
    apply_feature_normalization,
)


def test_per_clip_mean_std_zero_mean():
    x = jnp.arange(24, dtype=jnp.float32).reshape((4, 3, 2))

    result = apply_feature_normalization(
        x,
        FeatureNormConfig(
            kind="per_clip_mean_std",
            axes=("time", "frequency", "channel"),
        ),
    )

    assert abs(float(jnp.mean(result))) < 1e-6


def test_per_frequency_mean_std_zeroes_time_axis():
    x = jnp.arange(12, dtype=jnp.float32).reshape((3, 4, 1))

    result = apply_feature_normalization(
        x,
        FeatureNormConfig(kind="per_frequency_mean_std"),
    )

    assert float(jnp.max(jnp.abs(jnp.mean(result, axis=0)))) < 1e-6


def test_checkpoint_mean_std_vector_length_checked():
    x = jnp.ones((2, 4, 1), dtype=jnp.float32)

    with pytest.raises(ValueError, match="mean length"):
        apply_feature_normalization(
            x,
            FeatureNormConfig(
                kind="checkpoint_mean_std",
                mean=(0.0, 0.0, 0.0),
                std=(1.0, 1.0, 1.0),
            ),
        )


def test_kaldi_cmvn_and_affine_normalization():
    x = jnp.arange(24, dtype=jnp.float32).reshape((4, 3, 2))

    cmvn = apply_feature_normalization(x, FeatureNormConfig(kind="kaldi_cmvn"))
    affine = apply_feature_normalization(
        x, FeatureNormConfig(kind="affine", scale=2.0, bias=-1.0)
    )

    assert float(jnp.max(jnp.abs(jnp.mean(cmvn, axis=0)))) < 1e-6
    np.testing.assert_allclose(np.asarray(affine), np.asarray(x) * 2.0 - 1.0, rtol=1e-6)


def test_feature_normalization_op_batches_and_multiview_under_jit():
    op = FeatureNormalizationOp.from_config(
        FeatureNormConfig(kind="per_frequency_mean_std")
    )
    batched = {
        "features": jnp.arange(2 * 4 * 3 * 1, dtype=jnp.float32).reshape((2, 4, 3, 1))
    }
    multiview = {
        "features": jnp.arange(2 * 3 * 4 * 3 * 1, dtype=jnp.float32).reshape(
            (2, 3, 4, 3, 1)
        )
    }

    out_batched = jax.jit(op)(batched)["features"]
    out_multiview = jax.jit(op)(multiview)["features"]

    assert out_batched.shape == (2, 4, 3, 1)
    assert out_multiview.shape == (2, 3, 4, 3, 1)
    assert float(jnp.max(jnp.abs(jnp.mean(out_batched, axis=1)))) < 1e-6
    assert float(jnp.max(jnp.abs(jnp.mean(out_multiview, axis=2)))) < 1e-6
