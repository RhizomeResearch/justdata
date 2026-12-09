"""Tests for host OpenCV/NumPy Gaussian filters and device pure-JAX 9x9 Gaussian blur."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xylax.jax.prng import fold_sample_keys
from xylax.vision.device.photometric import GaussianBlur9x9Op, gaussian_blur_9x9
from xylax.vision.host.filters import (
    correlate_hwc,
    depthwise_hwc,
    gaussian_blur_hwc,
    gaussian_filter2d,
    reflect_indices,
    reflect_pad_hwc,
    splat_points,
)


@pytest.mark.parametrize("shape", [(9, 10), (9, 10, 3), (2, 9, 10, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize("padding", ["REFLECT", "SYMMETRIC", "CONSTANT"])
def test_host_gaussian_preserves_constant_image_shape_and_dtype(
    shape: tuple[int, ...],
    dtype: type[np.generic],
    padding: str,
) -> None:
    image = np.full(shape, 32, dtype=dtype)
    result = gaussian_filter2d(
        image,
        4,
        0.8,
        padding,  # type: ignore[arg-type]
        constant_values=32,
    )

    assert result.shape == image.shape
    assert result.dtype == np.dtype(dtype)
    # Integer output truncates after convolution.
    np.testing.assert_allclose(result, image, atol=1 if dtype is np.uint8 else 1e-5)


def test_host_gaussian_impulse_is_symmetric_and_preserves_total_weight() -> None:
    image = np.zeros((9, 9), dtype=np.float32)
    image[4, 4] = 1.0
    result = gaussian_filter2d(image, 3, 1.0, "CONSTANT")

    np.testing.assert_allclose(result.sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(result, result.T, atol=1e-7)
    np.testing.assert_allclose(result, result[::-1, ::-1], atol=1e-7)
    assert np.count_nonzero(result) == 9


def test_host_gaussian_zero_sigma_and_negative_sigma_validation() -> None:
    result = gaussian_filter2d(np.ones((5, 5), dtype=np.float32), sigma=0.0)
    assert np.isnan(result).all()

    with pytest.raises(ValueError, match="sigma_h must be >= 0"):
        gaussian_filter2d(np.ones((5, 5), dtype=np.float32), sigma=-1.0)


def test_host_gaussian_blur_hwc_reflect_padding_correlate_and_splat() -> None:
    np.testing.assert_array_equal(reflect_indices(1, 3), np.zeros(7, dtype=np.int32))
    np.testing.assert_array_equal(
        reflect_indices(4, 2), np.array([2, 1, 0, 1, 2, 3, 2, 1], dtype=np.int32)
    )

    img = np.arange(5 * 6 * 3, dtype=np.float32).reshape(5, 6, 3) / 100.0
    padded = reflect_pad_hwc(img, 2, 3)
    assert padded.shape == (9, 12, 3)

    # Zero sigmas preserve exact identity
    np.testing.assert_array_equal(gaussian_blur_hwc(img, 0.0, 0.0), img)
    # Constant image preserved under anisotropic blur
    const = np.full((8, 9, 3), 0.75, dtype=np.float32)
    blurred = gaussian_blur_hwc(const, 1.2, 0.6)
    assert blurred.dtype == np.float32
    np.testing.assert_allclose(blurred, const, atol=1e-6)

    # Correlation equals a depthwise pass over the reflect-padded image.
    k = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32) / 8.0
    np.testing.assert_allclose(
        correlate_hwc(img, k), depthwise_hwc(reflect_pad_hwc(img, 1, 1), k), atol=1e-5
    )

    # Bilinear splat spreads each weight over 4 pixels and drops out-of-bounds points.
    splat = splat_points(
        np.array([[1.5, 2.5], [-10.0, 0.0]], dtype=np.float32),
        np.array([4.0, 100.0], dtype=np.float32),
        (5, 6),
    )
    assert splat.shape == (5, 6)
    np.testing.assert_allclose(splat[1:3, 2:4], np.ones((2, 2), dtype=np.float32))
    np.testing.assert_allclose(splat.sum(), 4.0)


@jax.jit(static_argnames=("padding", "constant_values"))
def _jit_blur_9x9(
    image: jax.Array,
    sigma: jax.Array,
    *,
    padding: str = "REFLECT",
    constant_values: float = 0.0,
) -> jax.Array:
    return gaussian_blur_9x9(
        image,
        sigma,
        padding=padding,  # type: ignore[arg-type]
        constant_values=constant_values,
    )


# (1, 1, 3) and (3, 4, 3) are smaller than the filter radius (4).
@pytest.mark.parametrize("shape", [(9, 10), (1, 1, 3), (3, 4, 3), (2, 9, 10, 3)])
@pytest.mark.parametrize("padding", ["REFLECT", "SYMMETRIC", "CONSTANT"])
def test_device_gaussian_blur_9x9_preserves_constant_image(
    shape: tuple[int, ...],
    padding: str,
) -> None:
    image = jnp.full(shape, 0.35, dtype=jnp.float32)
    result = _jit_blur_9x9(
        image,
        jnp.float32(1.25),
        padding=padding,
        constant_values=0.35,
    )

    assert result.shape == shape
    assert result.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(result), np.asarray(image), atol=1e-6)


def test_device_gaussian_blur_9x9_impulse_matches_analytical_kernel() -> None:
    sigma = 1.3
    impulse = np.zeros((15, 15), dtype=np.float32)
    impulse[7, 7] = 1.0

    result = np.asarray(
        _jit_blur_9x9(jnp.asarray(impulse), jnp.float32(sigma), padding="CONSTANT")
    )
    np.testing.assert_allclose(result.sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(result, result.T, atol=1e-7)
    np.testing.assert_allclose(result, result[::-1, ::-1], atol=1e-7)
    assert np.count_nonzero(result) == 81

    xs = np.arange(-4, 5, dtype=np.float64)
    k1d = np.exp(-(xs**2) / (2.0 * sigma**2))
    k1d /= k1d.sum()
    expected_2d = np.outer(k1d, k1d).astype(np.float32)
    np.testing.assert_allclose(result[3:12, 3:12], expected_2d, atol=1e-6)


@pytest.mark.parametrize("padding", ["REFLECT", "SYMMETRIC", "CONSTANT"])
@pytest.mark.parametrize("sigma", [0.1, 2.0])
def test_device_gaussian_blur_9x9_matches_host_gaussian_filter2d(
    padding: str,
    sigma: float,
) -> None:
    rng = np.random.default_rng(42)
    img = rng.uniform(0.0, 1.0, size=(24, 28, 3)).astype(np.float32)

    host_out = gaussian_filter2d(
        img,
        filter_shape=9,
        sigma=sigma,
        padding=padding,  # type: ignore[arg-type]
        constant_values=0.0,
    )
    device_out = np.asarray(
        _jit_blur_9x9(
            jnp.asarray(img),
            jnp.float32(sigma),
            padding=padding,
            constant_values=0.0,
        )
    )
    np.testing.assert_allclose(device_out, host_out, atol=1e-6)


def test_device_gaussian_blur_9x9_zero_sigma_validation_and_op() -> None:
    # Zero sigma is exact identity; negative sigma raises ValueError
    img = jnp.arange(12 * 12 * 3, dtype=jnp.float32).reshape(12, 12, 3) / 432.0
    np.testing.assert_array_equal(
        np.asarray(_jit_blur_9x9(img, jnp.float32(0.0))), np.asarray(img)
    )
    with pytest.raises(ValueError, match="sigma"):
        gaussian_blur_9x9(img, -0.5)

    # GaussianBlur9x9Op with per-sample folded keys
    batch_img = jnp.stack([img, img * 0.5, 1.0 - img], axis=0)
    keys = fold_sample_keys(
        jax.random.key(7), 0, 0, jnp.arange(3, dtype=jnp.int32), op_index=0
    )

    op_off = GaussianBlur9x9Op(sigma_range=(0.5, 1.5), probability=0.0)
    out_off = jax.jit(op_off)({"image": batch_img}, keys)["image"]
    np.testing.assert_array_equal(np.asarray(out_off), np.asarray(batch_img))

    op_fixed = GaussianBlur9x9Op(sigma_range=(1.0, 1.0), probability=1.0)
    out_fixed = jax.jit(op_fixed)({"image": batch_img}, keys)["image"]
    expected = _jit_blur_9x9(batch_img, jnp.float32(1.0))
    np.testing.assert_allclose(np.asarray(out_fixed), np.asarray(expected), atol=1e-6)
