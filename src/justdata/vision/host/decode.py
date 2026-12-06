"""Shared Pillow uint8 RGB and strict grayscale PNG mask decoding with header guards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import io
import os
from pathlib import Path
import struct
from typing import Any, Literal, cast, get_args

import numpy as np

_MAX_IMAGE_BYTES = 256 * 1024**2
_MAX_IMAGE_DIM = 32_768
_MAX_IMAGE_PIXELS = 64_000_000

MAX_IMAGE_BYTES = _MAX_IMAGE_BYTES
MAX_IMAGE_DIM = _MAX_IMAGE_DIM
MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS

MaskDtype = Literal["uint8", "uint16"]
PngMaskDecodeMode = Literal["uint8", "uint16", "auto"]
MaskDecodeMode = Literal["uint8", "uint16", "auto", "panoptic"]
_PngMaskDtypeArg = PngMaskDecodeMode | np.dtype[Any] | type[np.unsignedinteger[Any]]
_MaskDtypeArg = MaskDecodeMode | np.dtype[Any] | type[np.unsignedinteger[Any]]

_PNG_SIGNATURE_AND_HEADER_CHUNK = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
# IHDR bit depth and grayscale colour type, at bytes 24 and 25 of the file.
_GRAYSCALE_PNG_HEADER: dict[str, bytes] = {
    "uint8": b"\x08\x00",
    "uint16": b"\x10\x00",
}
_GRAYSCALE_PIL_MODES = frozenset({"L", "I;16", "I;16B", "I;16L", "I"})
# Materialized categorical masks kept as-is under ``"auto"`` (negative ignore ids allowed).
_AUTO_MASK_ARRAY_DTYPES = frozenset(
    np.dtype(t) for t in (np.uint8, np.uint16, np.int16, np.int32, np.int64)
)
_INT64_MAX = int(np.iinfo(np.int64).max)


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
    # Callers may tighten the untrusted-input caps but never raise them.
    resolved: list[int] = []
    for name, value, cap in (
        ("max_bytes", max_bytes, _MAX_IMAGE_BYTES),
        ("max_dim", max_dim, _MAX_IMAGE_DIM),
        ("max_pixels", max_pixels, _MAX_IMAGE_PIXELS),
    ):
        limit = cap if value is None else int(value)
        if not 0 < limit <= cap:
            raise ValueError(f"{name} must be in [1, {cap}]; got {limit}.")
        resolved.append(limit)
    limit_bytes, limit_dim, limit_pixels = resolved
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


def _read_bounded_file_bytes(
    path: str | os.PathLike[str],
    *,
    max_bytes: int | None = None,
    source_prefix: str = "Image",
) -> bytes:
    file_path = Path(path)
    limit_bytes, _, _ = _resolve_limits(max_bytes, None, None)
    if file_path.stat().st_size > limit_bytes:
        raise ValueError(
            f"{source_prefix} {file_path} exceeds the encoded-file limit of {limit_bytes} bytes."
        )
    raw = file_path.read_bytes()
    if len(raw) > limit_bytes:
        raise ValueError(
            f"{source_prefix} {file_path} exceeds the encoded-file limit of {limit_bytes} bytes."
        )
    return raw


def _open_bounded_image(
    source_input: bytes | bytearray | memoryview | Path,
    *,
    source: str,
    max_bytes: int | None,
    max_dim: int | None,
    max_pixels: int | None,
    decode_rgb: bool,
) -> tuple[int, int] | np.ndarray:
    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    if isinstance(source_input, Path):
        nbytes = source_input.stat().st_size
        pil_arg: Any = source_input
    else:
        nbytes = len(source_input)
        pil_arg = io.BytesIO(source_input)
    if nbytes > limit_bytes:
        raise ValueError(
            f"{source} exceeds the encoded-file limit of {limit_bytes} bytes."
        )

    pil_image, unidentified_error = _import_pil_image()
    try:
        with pil_image.open(pil_arg) as image:
            if decode_rgb:
                return _pil_to_rgb_uint8(
                    image,
                    source=source,
                    max_dim=limit_dim,
                    max_pixels=limit_pixels,
                )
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


def validate_image_bytes(
    contents: bytes | bytearray | memoryview,
    *,
    source: str = "image",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Validate encoded image byte budget and Pillow header without decoding pixels."""
    result = _open_bounded_image(
        contents,
        source=source,
        max_bytes=max_bytes,
        max_dim=max_dim,
        max_pixels=max_pixels,
        decode_rgb=False,
    )
    assert isinstance(result, tuple)
    return result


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
    result = _open_bounded_image(
        file_path,
        source=source,
        max_bytes=max_bytes,
        max_dim=max_dim,
        max_pixels=max_pixels,
        decode_rgb=False,
    )
    assert isinstance(result, tuple)
    return result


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

    # Out-of-range pixels are rejected rather than clipped: pre-normalized floats
    # (e.g. mean/std-scaled tensors) would otherwise silently lose every negative value.
    if array.size:
        is_float = np.issubdtype(array.dtype, np.floating)
        if is_float and not bool(np.all(np.isfinite(array))):
            raise ValueError(f"{source} contains NaN or Inf pixel values.")
        low, high = float(array.min()), float(array.max())
        if low < 0.0 or high > 255.0:
            raise ValueError(
                f"{source} pixel values span [{low}, {high}], outside [0, 255]; pass "
                "unnormalized [0, 255] or [0, 1] images."
            )
        if is_float and high <= 1.0:
            array = array * 255.0
    return np.ascontiguousarray(array.astype(np.uint8))


def _as_rgb_image(image: Any) -> Any:
    """Return ``image.convert("RGB")`` without Pillow's same-mode full copy."""
    pil_image, _ = _import_pil_image()
    if isinstance(image, pil_image.Image):
        # ICO, ICNS, and JPEG 2000 plugins settle the mode only while loading.
        image.load()
        if image.mode == "RGB":
            return image
    return image.convert("RGB")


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
    return np.array(_as_rgb_image(image), dtype=np.uint8, copy=True)


def decode_rgb_bytes(
    contents: bytes | bytearray | memoryview,
    *,
    source: str = "image",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode encoded image bytes to contiguous ``uint8 [H, W, 3]`` RGB."""
    result = _open_bounded_image(
        contents,
        source=source,
        max_bytes=max_bytes,
        max_dim=max_dim,
        max_pixels=max_pixels,
        decode_rgb=True,
    )
    assert isinstance(result, np.ndarray)
    return result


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
    result = _open_bounded_image(
        file_path,
        source=source,
        max_bytes=max_bytes,
        max_dim=max_dim,
        max_pixels=max_pixels,
        decode_rgb=True,
    )
    assert isinstance(result, np.ndarray)
    return result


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


def _normalize_mask_dtype(
    dtype: Any,
    *,
    allow_panoptic: bool,
) -> MaskDecodeMode:
    """Map a mask mode string or ``np.uint8``/``np.uint16`` dtype to its mode name."""
    allowed: tuple[str, ...] = get_args(
        MaskDecodeMode if allow_panoptic else PngMaskDecodeMode
    )
    if isinstance(dtype, str):
        if dtype in allowed:
            return cast(MaskDecodeMode, dtype)
    elif isinstance(dtype, (np.dtype, type)):
        try:
            np_dtype = np.dtype(dtype)
        except TypeError:
            np_dtype = None
        if np_dtype == np.dtype(np.uint8):
            return "uint8"
        if np_dtype == np.dtype(np.uint16):
            return "uint16"
    modes = ", ".join(repr(mode) for mode in allowed)
    raise ValueError(
        f"mask dtype must be one of {modes} (or np.uint8 / np.uint16); got {dtype!r}."
    )


def decode_mask_png(
    contents: bytes | bytearray | memoryview,
    *,
    dtype: _PngMaskDtypeArg = "auto",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode a grayscale PNG mask to contiguous 2-D ``[H, W]`` ``uint8`` or ``uint16``.

    Enforces strict 16-byte PNG signature + IHDR chunk header validation and
    single-channel 8-bit/16-bit grayscale bit-depth/colour-type checks ahead of
    Pillow so paletted, RGB, RGBA, or non-PNG inputs fail before decoding.
    ``dtype="auto"`` follows the IHDR bit depth; ``"uint8"``/``"uint16"`` require it.
    """
    mode = _normalize_mask_dtype(dtype, allow_panoptic=False)
    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    raw = bytes(contents)
    if len(raw) > limit_bytes:
        raise ValueError(f"Mask exceeds the encoded-file limit of {limit_bytes} bytes.")

    header = raw[24:26] if len(raw) >= 26 else b""
    if len(raw) < 26 or raw[:16] != _PNG_SIGNATURE_AND_HEADER_CHUNK:
        resolved = None
    elif mode == "auto":
        resolved = next(
            (name for name, ihdr in _GRAYSCALE_PNG_HEADER.items() if ihdr == header),
            None,
        )
    else:
        resolved = mode if _GRAYSCALE_PNG_HEADER[mode] == header else None
    if resolved is None:
        raise ValueError(_grayscale_png_error(mode))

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
        raise ValueError(_grayscale_png_error(resolved))
    return np.ascontiguousarray(array.astype(np.dtype(resolved), copy=False))


def _grayscale_png_error(mode: str) -> str:
    if mode == "auto":
        return "masks must be 8-bit or 16-bit grayscale PNG"
    return f"masks must be {np.dtype(mode).itemsize * 8}-bit grayscale PNG"


def _encoded_mask_bytes(value: Any, *, max_bytes: int | None) -> bytes | None:
    """Return encoded bytes for bytes/path/``{bytes, path}`` payloads, else ``None``."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, (str, os.PathLike)):
        return _read_bounded_file_bytes(
            value, max_bytes=max_bytes, source_prefix="Mask"
        )
    if isinstance(value, Mapping):
        raw_bytes = value.get("bytes")
        if raw_bytes is not None:
            return bytes(raw_bytes)
        raw_path = value.get("path")
        if raw_path:
            return _read_bounded_file_bytes(
                raw_path, max_bytes=max_bytes, source_prefix="Mask"
            )
        raise ValueError(
            "Mask mapping payload must contain non-null 'bytes' or 'path'."
        )
    return None


def _is_pil_image(value: Any) -> bool:
    return (
        hasattr(value, "size") and hasattr(value, "mode") and hasattr(value, "convert")
    )


def _mask_array_2d(array: np.ndarray, *, source: str) -> np.ndarray:
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[:, :, 0]
    if array.ndim != 2:
        raise ValueError(
            f"{source} must have shape [H, W] or [H, W, 1]; got {tuple(array.shape)}."
        )
    return array


def _validate_mask_dims(
    array: np.ndarray,
    *,
    source: str,
    max_dim: int | None,
    max_pixels: int | None,
) -> None:
    validate_image_dimensions(
        int(array.shape[1]),
        int(array.shape[0]),
        source=source,
        max_dim=max_dim,
        max_pixels=max_pixels,
    )


def decode_mask_payload(
    value: Any,
    *,
    dtype: _MaskDtypeArg = "auto",
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode mask PNG bytes/paths/HF dicts, PIL images, or arrays to a 2-D ``[H, W]`` mask.

    ``"uint8"``/``"uint16"`` require that grayscale PNG bit depth (or range-check
    bool/integer arrays into it). ``"auto"`` follows the PNG bit depth, keeps
    materialized ``uint8``/``uint16``/``int16``/``int32``/``int64`` arrays (including
    negative ignore values) as they are, and casts bool arrays to ``uint8``.
    ``"panoptic"`` delegates to ``decode_panoptic_mask_payload``.
    """
    mode = _normalize_mask_dtype(dtype, allow_panoptic=True)
    if mode == "panoptic":
        return decode_panoptic_mask_payload(
            value, max_bytes=max_bytes, max_dim=max_dim, max_pixels=max_pixels
        )

    raw = _encoded_mask_bytes(value, max_bytes=max_bytes)
    if raw is not None:
        return decode_mask_png(
            raw,
            dtype=mode,
            max_bytes=max_bytes,
            max_dim=max_dim,
            max_pixels=max_pixels,
        )

    if _is_pil_image(value):
        if value.mode not in _GRAYSCALE_PIL_MODES:
            raise ValueError(
                f"Mask PIL image must be grayscale; got mode {value.mode!r}."
            )
        value = np.array(value, copy=True)

    array = _mask_array_2d(np.asarray(value), source="Mask array")
    # Class ids must survive the cast exactly; astype would truncate floats and wrap
    # out-of-range integers into valid-looking labels.
    if array.dtype != np.bool_ and not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"Mask array must have a bool or integer dtype; got {array.dtype}."
        )
    _validate_mask_dims(
        array, source="Mask array", max_dim=max_dim, max_pixels=max_pixels
    )
    if mode == "auto":
        if array.dtype == np.bool_:
            return np.ascontiguousarray(array.astype(np.uint8))
        if array.dtype not in _AUTO_MASK_ARRAY_DTYPES:
            raise ValueError(
                "Mask array must have a uint8/uint16/int16/int32/int64 or bool dtype "
                f"under mask_dtype='auto'; got {array.dtype}."
            )
        return np.ascontiguousarray(array)

    target = np.dtype(mode)
    if array.size and np.issubdtype(array.dtype, np.integer):
        low, high = int(array.min()), int(array.max())
        limits = np.iinfo(target.name)
        if low < limits.min or high > limits.max:
            raise ValueError(
                f"Mask array values span [{low}, {high}], outside the {target} "
                f"range [{limits.min}, {limits.max}]."
            )
    return np.ascontiguousarray(array.astype(target, copy=False))


def decode_panoptic_mask_payload(
    value: Any,
    *,
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray:
    """Decode a panoptic segment-id map to a contiguous 2-D ``int64 [H, W]`` array.

    COCO RGB/RGBA PNGs, PIL images, and ``uint8 [H, W, 3|4]`` arrays decode as
    ``R + 256*G + 65536*B``; 8/16-bit grayscale PNGs and integer arrays keep their ids.
    """
    from justdata.vision.host.panoptic_targets import decode_panoptic_rgb

    limit_bytes, limit_dim, limit_pixels = _resolve_limits(
        max_bytes, max_dim, max_pixels
    )
    raw = _encoded_mask_bytes(value, max_bytes=limit_bytes)
    if raw is not None:
        if len(raw) > limit_bytes:
            raise ValueError(
                f"Mask exceeds the encoded-file limit of {limit_bytes} bytes."
            )
        if len(raw) < 26 or raw[:16] != _PNG_SIGNATURE_AND_HEADER_CHUNK:
            raise ValueError("panoptic_mask must be a valid PNG")
        bit_depth, colour_type = raw[24], raw[25]
        if colour_type == 0 and bit_depth in (8, 16):
            gray = decode_mask_png(
                raw,
                dtype="auto",
                max_bytes=limit_bytes,
                max_dim=limit_dim,
                max_pixels=limit_pixels,
            )
            return np.ascontiguousarray(gray.astype(np.int64))
        if colour_type in (2, 6) and bit_depth == 8:
            rgb = decode_rgb_bytes(
                raw,
                source="Panoptic mask PNG",
                max_bytes=limit_bytes,
                max_dim=limit_dim,
                max_pixels=limit_pixels,
            )
            return decode_panoptic_rgb(rgb)
        raise ValueError(
            "panoptic masks must be 8-bit RGB/RGBA or 8/16-bit grayscale PNG"
        )

    if _is_pil_image(value):
        if value.mode in ("RGB", "RGBA"):
            value = np.array(_as_rgb_image(value), dtype=np.uint8)
        elif value.mode in _GRAYSCALE_PIL_MODES:
            value = np.array(value, copy=True)
        else:
            raise ValueError(f"Unsupported PIL mode {value.mode!r} for panoptic_mask.")

    array = np.asarray(value)
    if array.ndim == 3 and array.shape[-1] in (3, 4) and array.dtype == np.uint8:
        _validate_mask_dims(
            array, source="Panoptic mask", max_dim=limit_dim, max_pixels=limit_pixels
        )
        return decode_panoptic_rgb(array[:, :, :3])
    array = _mask_array_2d(array, source="Panoptic mask")
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"Panoptic mask must have an integer dtype; got {array.dtype}."
        )
    _validate_mask_dims(
        array, source="Panoptic mask", max_dim=limit_dim, max_pixels=limit_pixels
    )
    if array.size and array.dtype == np.uint64 and int(array.max()) > _INT64_MAX:
        raise ValueError("Panoptic mask ids must fit int64.")
    return np.ascontiguousarray(array.astype(np.int64, copy=False))


@dataclass(frozen=True)
class DecodeVisionImage:
    """Picklable HostTransform decoding raw image (and optional mask) payloads.

    A top-level ``"path"`` is always removed: it is decoded as the image when
    ``image_key`` is absent or ``None`` and recorded as ``metadata["path"]`` /
    ``metadata["filename"]`` when those are absent.
    """

    image_key: str = "image"
    mask_key: str | None = None
    mask_dtype: _MaskDtypeArg = "auto"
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
        # Stored as the mode string: the op is hashed into cache fingerprints as
        # canonical JSON, so np.uint8 / np.uint16 hash like "uint8" / "uint16".
        object.__setattr__(
            self,
            "mask_dtype",
            _normalize_mask_dtype(self.mask_dtype, allow_panoptic=True),
        )
        _resolve_limits(self.max_bytes, self.max_dim, self.max_pixels)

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
        raw_path = out.pop("path", None)
        if raw_path is not None and not isinstance(raw_path, (str, os.PathLike)):
            raise TypeError(
                f"'path' must be a str or os.PathLike; got {type(raw_path).__name__}."
            )

        image = out.get(self.image_key)
        if image is None:
            image = raw_path
        if image is not None:
            out[self.image_key] = decode_rgb_payload(
                image,
                source=self.image_key,
                max_bytes=self.max_bytes,
                max_dim=self.max_dim,
                max_pixels=self.max_pixels,
            )
        elif self.image_key in out:
            raise ValueError(
                f"Sample {self.image_key!r} is None and the sample has no 'path'."
            )

        if raw_path is not None:
            path_str = os.fspath(raw_path)
            metadata = dict(out.get("metadata") or {})
            metadata.setdefault("path", path_str)
            metadata.setdefault("filename", Path(path_str).name)
            out["metadata"] = metadata

        if self.mask_key is not None and out.get(self.mask_key) is not None:
            out[self.mask_key] = decode_mask_payload(
                out[self.mask_key],
                dtype=self.mask_dtype,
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
    "MaskDecodeMode",
    "MaskDtype",
    "PngMaskDecodeMode",
    "_MAX_IMAGE_BYTES",
    "_MAX_IMAGE_DIM",
    "_MAX_IMAGE_PIXELS",
    "decode_mask_payload",
    "decode_mask_png",
    "decode_panoptic_mask_payload",
    "decode_rgb_bytes",
    "decode_rgb_file",
    "decode_rgb_payload",
    "normalize_rgb_array",
    "validate_image_bytes",
    "validate_image_dimensions",
    "validate_image_file",
]
