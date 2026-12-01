"""Shared Pillow uint8 RGB and strict grayscale PNG mask decoding with header guards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import io
import os
from pathlib import Path
import struct
from typing import Any, Literal, get_args

import numpy as np

_MAX_IMAGE_BYTES = 256 * 1024**2
_MAX_IMAGE_DIM = 32_768
_MAX_IMAGE_PIXELS = 64_000_000

MAX_IMAGE_BYTES = _MAX_IMAGE_BYTES
MAX_IMAGE_DIM = _MAX_IMAGE_DIM
MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS

MaskDtype = Literal["uint8", "uint16"]

_PNG_SIGNATURE_AND_HEADER_CHUNK = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
# IHDR bit depth and grayscale colour type, at bytes 24 and 25 of the file.
_GRAYSCALE_PNG_HEADER: dict[np.dtype[Any], bytes] = {
    np.dtype(np.uint8): b"\x08\x00",
    np.dtype(np.uint16): b"\x10\x00",
}


def _import_pil_image() -> tuple[Any, type[Exception]]:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for vision image decoding and validation. "
            "Install justdata with the vision extra."
        ) from exc
    return Image, UnidentifiedImageError


def _resolve_limits(
    max_bytes: int | None,
    max_dim: int | None,
    max_pixels: int | None,
) -> tuple[int, int, int]:
    limit_bytes = _MAX_IMAGE_BYTES if max_bytes is None else int(max_bytes)
    limit_dim = _MAX_IMAGE_DIM if max_dim is None else int(max_dim)
    limit_pixels = _MAX_IMAGE_PIXELS if max_pixels is None else int(max_pixels)
    if limit_bytes <= 0:
        raise ValueError(f"max_bytes must be positive; got {limit_bytes}.")
    if limit_dim <= 0:
        raise ValueError(f"max_dim must be positive; got {limit_dim}.")
    if limit_pixels <= 0:
        raise ValueError(f"max_pixels must be positive; got {limit_pixels}.")
    return limit_bytes, limit_dim, limit_pixels


def validate_image_dimensions(
    width: int,
    height: int,
    *,
    source: str = "image",
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Validate decoded image dimensions against per-dimension and pixel caps."""
    _, limit_dim, limit_pixels = _resolve_limits(None, max_dim, max_pixels)
    if width <= 0 or height <= 0:
        raise ValueError(f"{source} has invalid dimensions {width}x{height}.")
    if width > limit_dim or height > limit_dim:
        raise ValueError(
            f"{source} dimensions {width}x{height} exceed the "
            f"per-dimension limit of {limit_dim}."
        )
    pixels = width * height
    if pixels > limit_pixels:
        raise ValueError(
            f"{source} has {pixels} decoded pixels, exceeding the "
            f"limit of {limit_pixels}."
        )
    return width, height


def validate_image_bytes(
    contents: bytes | bytearray | memoryview,
    *,
    source: str = "image",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Validate encoded image byte budget and Pillow header without decoding pixels."""
    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    nbytes = len(contents)
    if nbytes > limit_bytes:
        raise ValueError(
            f"{source} exceeds the encoded-file limit of {limit_bytes} bytes."
        )

    pil_image, unidentified_error = _import_pil_image()
    try:
        with pil_image.open(io.BytesIO(contents)) as image:
            width, height = image.size
    except (pil_image.DecompressionBombError, unidentified_error, OSError) as exc:
        raise ValueError(f"{source} has an invalid image header.") from exc

    return validate_image_dimensions(
        int(width),
        int(height),
        source=source,
        max_dim=limit_dim,
        max_pixels=limit_pixels,
    )


def validate_image_file(
    path: str | os.PathLike[str],
    *,
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
    label: str | None = None,
) -> tuple[int, int]:
    """Validate an on-disk image's byte size and Pillow header without decoding pixels."""
    file_path = Path(path)
    source = label if label is not None else f"Image {file_path}"
    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    size = file_path.stat().st_size
    if size > limit_bytes:
        raise ValueError(
            f"{source} exceeds the encoded-file limit of {limit_bytes} bytes."
        )

    pil_image, unidentified_error = _import_pil_image()
    try:
        with pil_image.open(file_path) as image:
            width, height = image.size
    except (pil_image.DecompressionBombError, unidentified_error, OSError) as exc:
        raise ValueError(f"{source} has an invalid image header.") from exc

    return validate_image_dimensions(
        int(width),
        int(height),
        source=source,
        max_dim=limit_dim,
        max_pixels=limit_pixels,
    )


def normalize_rgb_array(
    image: np.ndarray,
    *,
    source: str = "image",
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Normalize an array to contiguous ``uint8 [H, W, 3]`` RGB with dimension guards."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[..., np.newaxis]
    elif array.ndim != 3:
        raise ValueError(
            f"{source} must have rank 2 or 3; got shape {tuple(array.shape)}."
        )

    # Convert CHW ([C, H, W] with C <= 4 and W > 4) to HWC.
    if array.shape[0] <= 4 and array.shape[-1] > 4:
        array = np.transpose(array, (1, 2, 0))

    height, width, channels = (
        int(array.shape[0]),
        int(array.shape[1]),
        int(array.shape[2]),
    )
    validate_image_dimensions(
        width,
        height,
        source=source,
        max_dim=max_dim,
        max_pixels=max_pixels,
    )

    if channels == 1:
        array = np.repeat(array, 3, axis=-1)
    elif channels > 3:
        array = array[..., :3]
    elif channels != 3:
        raise ValueError(
            f"{source} must have 1, 3, or >=4 channels; got {channels} channels."
        )

    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)

    if np.issubdtype(array.dtype, np.floating) and array.size:
        max_value = float(np.nanmax(array))
        if max_value <= 1.0:
            array = array * 255.0
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


def _pil_to_rgb_uint8(
    image: Any,
    *,
    source: str,
    max_dim: int | None,
    max_pixels: int | None,
) -> np.ndarray:
    width, height = image.size
    validate_image_dimensions(
        int(width),
        int(height),
        source=source,
        max_dim=max_dim,
        max_pixels=max_pixels,
    )
    rgb = image.convert("RGB")
    return np.array(rgb, dtype=np.uint8, copy=True)


def decode_rgb_bytes(
    contents: bytes | bytearray | memoryview,
    *,
    source: str = "image",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode encoded image bytes to contiguous ``uint8 [H, W, 3]`` RGB."""
    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    if len(contents) > limit_bytes:
        raise ValueError(
            f"{source} exceeds the encoded-file limit of {limit_bytes} bytes."
        )

    pil_image, unidentified_error = _import_pil_image()
    try:
        with pil_image.open(io.BytesIO(contents)) as image:
            return _pil_to_rgb_uint8(
                image,
                source=source,
                max_dim=limit_dim,
                max_pixels=limit_pixels,
            )
    except (pil_image.DecompressionBombError, unidentified_error, OSError) as exc:
        raise ValueError(f"{source} has an invalid image header.") from exc


def decode_rgb_file(
    path: str | os.PathLike[str],
    *,
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
    label: str | None = None,
) -> np.ndarray:
    """Decode an on-disk image file to contiguous ``uint8 [H, W, 3]`` RGB."""
    file_path = Path(path)
    source = label if label is not None else f"Image {file_path}"
    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    size = file_path.stat().st_size
    if size > limit_bytes:
        raise ValueError(
            f"{source} exceeds the encoded-file limit of {limit_bytes} bytes."
        )

    pil_image, unidentified_error = _import_pil_image()
    try:
        with pil_image.open(file_path) as image:
            return _pil_to_rgb_uint8(
                image,
                source=source,
                max_dim=limit_dim,
                max_pixels=limit_pixels,
            )
    except (pil_image.DecompressionBombError, unidentified_error, OSError) as exc:
        raise ValueError(f"{source} has an invalid image header.") from exc


def decode_rgb_payload(
    value: Any,
    *,
    source: str = "image",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode raw bytes, paths, HF ``{bytes, path}`` dicts, PIL images, or arrays to RGB uint8."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return decode_rgb_bytes(
            value,
            source=source,
            max_bytes=max_bytes,
            max_dim=max_dim,
            max_pixels=max_pixels,
        )
    if isinstance(value, (str, os.PathLike)):
        return decode_rgb_file(
            value,
            max_bytes=max_bytes,
            max_dim=max_dim,
            max_pixels=max_pixels,
            label=source if source != "image" else None,
        )
    if isinstance(value, Mapping):
        raw_bytes = value.get("bytes")
        raw_path = value.get("path")
        resolved_source = str(raw_path) if raw_path else source
        if raw_bytes is not None:
            return decode_rgb_bytes(
                raw_bytes,
                source=resolved_source,
                max_bytes=max_bytes,
                max_dim=max_dim,
                max_pixels=max_pixels,
            )
        if raw_path:
            return decode_rgb_file(
                raw_path,
                max_bytes=max_bytes,
                max_dim=max_dim,
                max_pixels=max_pixels,
            )
        raise ValueError(
            f"{source} mapping payload must contain non-null 'bytes' or 'path'."
        )
    if hasattr(value, "size") and hasattr(value, "convert"):
        return _pil_to_rgb_uint8(
            value,
            source=source,
            max_dim=max_dim,
            max_pixels=max_pixels,
        )
    return normalize_rgb_array(
        np.asarray(value),
        source=source,
        max_dim=max_dim,
        max_pixels=max_pixels,
    )


def decode_mask_png(
    contents: bytes | bytearray | memoryview,
    *,
    dtype: np.dtype[Any] | type[np.unsignedinteger[Any]] | str = np.uint8,
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode a grayscale PNG mask to contiguous ``[H, W, 1]`` ``uint8`` or ``uint16``.

    Enforces strict 16-byte PNG signature + IHDR chunk header validation and
    single-channel 8-bit/16-bit grayscale bit-depth/colour-type checks ahead of
    Pillow so paletted, RGB, RGBA, or non-PNG inputs fail before decoding.
    """
    np_dtype = np.dtype(dtype)
    if np_dtype not in _GRAYSCALE_PNG_HEADER:
        raise ValueError("dtype must be uint8 or uint16")

    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    raw = bytes(contents)
    if len(raw) > limit_bytes:
        raise ValueError(f"Mask exceeds the encoded-file limit of {limit_bytes} bytes.")

    expected_bits = np_dtype.itemsize * 8
    if (
        len(raw) < 26
        or raw[:16] != _PNG_SIGNATURE_AND_HEADER_CHUNK
        or raw[24:26] != _GRAYSCALE_PNG_HEADER[np_dtype]
    ):
        raise ValueError(f"masks must be {expected_bits}-bit grayscale PNG")

    width, height = struct.unpack(">II", raw[16:24])
    validate_image_dimensions(
        int(width),
        int(height),
        source="Mask PNG",
        max_dim=limit_dim,
        max_pixels=limit_pixels,
    )

    pil_image, unidentified_error = _import_pil_image()
    try:
        with pil_image.open(io.BytesIO(raw)) as image:
            decoded_w, decoded_h = image.size
            if (int(decoded_w), int(decoded_h)) != (int(width), int(height)):
                raise ValueError(
                    "Mask PNG IHDR dimensions disagree with Pillow header."
                )
            array = np.array(image, copy=True)
    except (pil_image.DecompressionBombError, unidentified_error, OSError) as exc:
        raise ValueError("Mask PNG has an invalid image payload.") from exc

    if array.ndim != 2:
        raise ValueError(f"masks must be {expected_bits}-bit grayscale PNG")
    return np.ascontiguousarray(array.astype(np_dtype, copy=False)[..., np.newaxis])


def decode_mask_payload(
    value: Any,
    *,
    dtype: np.dtype[Any] | type[np.unsignedinteger[Any]] | str = np.uint8,
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode raw PNG bytes/paths/HF dicts or pass through bool/integer mask arrays."""
    np_dtype = np.dtype(dtype)
    if np_dtype not in _GRAYSCALE_PNG_HEADER:
        raise ValueError("dtype must be uint8 or uint16")

    if isinstance(value, (bytes, bytearray, memoryview)):
        return decode_mask_png(
            value,
            dtype=np_dtype,
            max_bytes=max_bytes,
            max_dim=max_dim,
            max_pixels=max_pixels,
        )
    if isinstance(value, (str, os.PathLike)):
        file_path = Path(value)
        limit_bytes, _, _ = _resolve_limits(max_bytes, max_dim, max_pixels)
        if file_path.stat().st_size > limit_bytes:
            raise ValueError(
                f"Mask {file_path} exceeds the encoded-file limit of {limit_bytes} bytes."
            )
        return decode_mask_png(
            file_path.read_bytes(),
            dtype=np_dtype,
            max_bytes=max_bytes,
            max_dim=max_dim,
            max_pixels=max_pixels,
        )
    if isinstance(value, Mapping):
        raw_bytes = value.get("bytes")
        raw_path = value.get("path")
        if raw_bytes is not None:
            return decode_mask_png(
                raw_bytes,
                dtype=np_dtype,
                max_bytes=max_bytes,
                max_dim=max_dim,
                max_pixels=max_pixels,
            )
        if raw_path:
            return decode_mask_payload(
                raw_path,
                dtype=np_dtype,
                max_bytes=max_bytes,
                max_dim=max_dim,
                max_pixels=max_pixels,
            )
        raise ValueError(
            "Mask mapping payload must contain non-null 'bytes' or 'path'."
        )

    array = np.asarray(value)
    if array.ndim == 2:
        height, width = int(array.shape[0]), int(array.shape[1])
        array = array[..., np.newaxis]
    elif array.ndim == 3 and array.shape[-1] == 1:
        height, width = int(array.shape[0]), int(array.shape[1])
    else:
        raise ValueError(
            f"Mask array must have shape [H, W] or [H, W, 1]; got {tuple(array.shape)}."
        )
    # Class ids must survive the cast exactly; astype would truncate floats and wrap
    # out-of-range integers into valid-looking labels.
    if array.dtype != np.bool_ and not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"Mask array must have a bool or integer dtype; got {array.dtype}."
        )
    if array.size and np.issubdtype(array.dtype, np.integer):
        low, high = int(array.min()), int(array.max())
        limits = np.iinfo(np_dtype.name)
        if low < limits.min or high > limits.max:
            raise ValueError(
                f"Mask array values span [{low}, {high}], outside the {np_dtype} "
                f"range [{limits.min}, {limits.max}]."
            )
    validate_image_dimensions(
        width,
        height,
        source="Mask array",
        max_dim=max_dim,
        max_pixels=max_pixels,
    )
    return np.ascontiguousarray(array.astype(np_dtype, copy=False))


@dataclass(frozen=True)
class DecodeVisionImage:
    """Picklable HostTransform decoding raw image (and optional mask) payloads."""

    image_key: str = "image"
    mask_key: str | None = None
    mask_dtype: MaskDtype = "uint8"
    max_bytes: int | None = None
    max_dim: int | None = None
    max_pixels: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")
        if self.mask_key is not None and (
            not isinstance(self.mask_key, str) or not self.mask_key
        ):
            raise ValueError("mask_key must be a non-empty string or None.")
        if self.mask_dtype not in get_args(MaskDtype):
            raise ValueError("mask_dtype must be 'uint8' or 'uint16'.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        out = dict(sample)
        if self.image_key in out:
            out[self.image_key] = decode_rgb_payload(
                out[self.image_key],
                source=self.image_key,
                max_bytes=self.max_bytes,
                max_dim=self.max_dim,
                max_pixels=self.max_pixels,
            )
        if self.mask_key is not None and self.mask_key in out:
            out[self.mask_key] = decode_mask_payload(
                out[self.mask_key],
                dtype=self.mask_dtype,
                max_bytes=self.max_bytes,
                max_dim=self.max_dim,
                max_pixels=self.max_pixels,
            )
        return out


@dataclass(frozen=True)
class NormalizeVisionRecord:
    """Picklable HostTransform normalizing ``sample[image_key]`` to ``uint8 [H, W, 3]``."""

    image_key: str = "image"
    max_bytes: int | None = None
    max_dim: int | None = None
    max_pixels: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        if self.image_key not in sample:
            return dict(sample)
        out = dict(sample)
        out[self.image_key] = decode_rgb_payload(
            out[self.image_key],
            source=self.image_key,
            max_bytes=self.max_bytes,
            max_dim=self.max_dim,
            max_pixels=self.max_pixels,
        )
        return out


__all__ = [
    "DecodeVisionImage",
    "MAX_IMAGE_BYTES",
    "MAX_IMAGE_DIM",
    "MAX_IMAGE_PIXELS",
    "MaskDtype",
    "NormalizeVisionRecord",
    "_MAX_IMAGE_BYTES",
    "_MAX_IMAGE_DIM",
    "_MAX_IMAGE_PIXELS",
    "decode_mask_payload",
    "decode_mask_png",
    "decode_rgb_bytes",
    "decode_rgb_file",
    "decode_rgb_payload",
    "normalize_rgb_array",
    "validate_image_bytes",
    "validate_image_dimensions",
    "validate_image_file",
]
