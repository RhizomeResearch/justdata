"""Mini-C nearest-neighbor pixelate corruption (pure NumPy, version 2.0.0)."""

from __future__ import annotations

import numpy as np

from justdata.vision.host.corruptions.registry import (
    _DECODED_RGB_DOMAIN,
    CorruptionDescriptor,
    SeedKey,
    _get_severity_index,
    register_corruption,
)

PIXELATE_RATIOS = (0.6, 0.5, 0.4, 0.3, 0.25)

DIGITAL_DESCRIPTOR = CorruptionDescriptor(
    name="digital",
    version="2.0.0",
    input_domain=_DECODED_RGB_DOMAIN,
    input_dtypes=("uint8", "float32"),
    output_domain=_DECODED_RGB_DOMAIN,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=(1, 2, 3, 4, 5),
    severity_parameters=tuple(
        (level, (("downsample_ratio", ratio),))
        for level, ratio in enumerate(PIXELATE_RATIOS, start=1)
    ),
    uses_randomness=False,
    seed_contract="caller_supplied_stateless_seed; accepted_and_ignored",
    clipping_policy="clip_float32_to_closed_interval_0_255_after_resize",
    rounding_policy="clip_then_truncate_toward_zero",
    implementation="justdata_minic_nearest_pixelate_numpy_v2",
    implementation_parameters=(
        ("downsample_dimension_rounding", "truncate_toward_zero"),
        ("downsample_interpolation", "nearest"),
        ("upsample_interpolation", "nearest"),
    ),
)


def _nearest_resize_hwc(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Half-pixel-center nearest resize matching TensorFlow ``tf.image.resize(..., 'nearest')``."""
    in_h, in_w = int(image.shape[0]), int(image.shape[1])
    y_idx = np.minimum(
        np.floor((np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h)).astype(
            np.int32
        ),
        in_h - 1,
    )
    x_idx = np.minimum(
        np.floor((np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w)).astype(
            np.int32
        ),
        in_w - 1,
    )
    return np.ascontiguousarray(image[y_idx][:, x_idx])


@register_corruption("digital", descriptor=DIGITAL_DESCRIPTOR)
def pixelate(image: np.ndarray, severity: int, seed: SeedKey) -> np.ndarray:
    """Pixelate an RGB image by nearest-neighbor downsampling and upsampling."""
    del seed
    idx = _get_severity_index(severity)
    ratio = float(PIXELATE_RATIOS[idx])
    h, w = int(image.shape[0]), int(image.shape[1])
    h_small = max(1, int(h * ratio))
    w_small = max(1, int(w * ratio))
    img_small = _nearest_resize_hwc(image, h_small, w_small)
    return _nearest_resize_hwc(img_small, h, w)


__all__ = ["DIGITAL_DESCRIPTOR", "PIXELATE_RATIOS", "pixelate"]
