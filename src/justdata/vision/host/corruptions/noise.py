"""Mini-C additive Gaussian noise corruption (NumPy PCG64, version 2.0.0)."""

from __future__ import annotations

import numpy as np

from justdata.vision.host.corruptions.registry import (
    _DECODED_RGB_DOMAIN,
    CorruptionDescriptor,
    SeedKey,
    _get_severity_index,
    register_corruption,
    rng_from_seed,
)

NOISE_STD = (8.0, 12.0, 18.0, 26.0, 38.0)

NOISE_DESCRIPTOR = CorruptionDescriptor(
    name="noise",
    version="2.0.0",
    input_domain=_DECODED_RGB_DOMAIN,
    input_dtypes=("uint8", "float32"),
    output_domain=_DECODED_RGB_DOMAIN,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=(1, 2, 3, 4, 5),
    severity_parameters=tuple(
        (level, (("standard_deviation_0_255", std),))
        for level, std in enumerate(NOISE_STD, start=1)
    ),
    uses_randomness=True,
    seed_contract="caller_supplied_stateless_seed; numpy_seedsequence_pcg64",
    clipping_policy="clip_float32_to_closed_interval_0_255",
    rounding_policy="clip_then_truncate_toward_zero",
    implementation="justdata_minic_gaussian_noise_numpy_v2",
)


@register_corruption("noise", descriptor=NOISE_DESCRIPTOR)
def gaussian_noise(image: np.ndarray, severity: int, seed: SeedKey) -> np.ndarray:
    """Apply additive zero-mean Gaussian noise in ``[0, 255]`` space."""
    idx = _get_severity_index(severity)
    std = float(NOISE_STD[idx])
    rng = rng_from_seed(seed)
    noise = rng.normal(loc=0.0, scale=std, size=image.shape).astype(np.float32)
    return np.clip(np.asarray(image, dtype=np.float32) + noise, 0.0, 255.0)


__all__ = ["NOISE_DESCRIPTOR", "NOISE_STD", "gaussian_noise"]
