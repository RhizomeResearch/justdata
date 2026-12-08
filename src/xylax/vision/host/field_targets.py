"""Depth, optical-flow, and camera dense target families (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self, get_args

import numpy as np

from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.specs import _SerializableConfig
from xylax.vision.host.geometry import (
    MapInterpolation,
    _finite_float32,
    _finite_number,
)

if TYPE_CHECKING:
    from xylax.vision.host.geometry import SpatialView

_MAP_INTERPOLATIONS: tuple[str, ...] = get_args(MapInterpolation)
_CAMERA_FIELDS = frozenset({"intrinsics", "extrinsics"})


def _check_interpolation(interpolation: Any) -> None:
    if interpolation not in _MAP_INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {_MAP_INTERPOLATIONS}")


def _float_field(
    sample: Mapping[str, Any], key: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Return ``sample[key]`` as a ``float32`` array of ``shape``; non-finite values are kept."""
    arr = np.asarray(sample[key])
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"{key} must be floating point; got {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{key} must have shape {list(shape)}; got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _map_schema(
    height: int, width: int, *channels: int
) -> tuple[dict[str, ArraySpec | BatchSchema], dict[str, ArraySpec | BatchSchema]]:
    return {
        "map": ArraySpec((None, height, width, *channels), "float32"),
        "valid_mask": ArraySpec((None, height, width), "bool"),
    }, {}


@dataclass(frozen=True)
class DepthTargetConfig(_SerializableConfig):
    """Depth target family of ``VisionDenseSpec`` (batch key ``depth``).

    Reads the required original-frame planar Z-depth ``depth: float[H, W]``.
    Replay resamples it with ``interpolation`` without rescaling values and emits
    ``map: float32[H, W]`` (``0`` where invalid) and ``valid_mask``: source-backed
    pixels whose depth is finite, above ``min_depth``, and at most ``max_depth``
    when set (for ``"bilinear"``, every positively weighted source pixel).
    """

    name: ClassVar[str] = "depth"
    input_keys: ClassVar[tuple[str, ...]] = ("depth",)

    min_depth: float = 0.0
    max_depth: float | None = None
    interpolation: MapInterpolation = "nearest"

    def validate(self) -> Self:
        min_depth = _finite_number("min_depth", self.min_depth)
        if min_depth < 0.0:
            raise ValueError("min_depth must be non-negative")
        object.__setattr__(self, "min_depth", min_depth)
        if self.max_depth is not None:
            max_depth = _finite_number("max_depth", self.max_depth)
            if max_depth <= min_depth:
                raise ValueError("max_depth must exceed min_depth")
            object.__setattr__(self, "max_depth", max_depth)
        _check_interpolation(self.interpolation)
        return self

    @property
    def required_input_keys(self) -> tuple[str, ...]:
        return self.input_keys

    @property
    def index_map(self) -> tuple[str, int] | None:
        return None

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        return {"depth": _float_field(sample, "depth", image_hw)}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        depth = inputs["depth"]
        valid = np.isfinite(depth) & (depth > self.min_depth)
        if self.max_depth is not None:
            valid &= depth <= self.max_depth
        values, valid = view.float_map(depth, 0.0, self.interpolation, valid)
        return {"map": values, "valid_mask": valid}

    def schema(
        self, height: int, width: int
    ) -> tuple[dict[str, ArraySpec | BatchSchema], dict[str, ArraySpec | BatchSchema]]:
        return _map_schema(height, width)


@dataclass(frozen=True)
class FlowTargetConfig(_SerializableConfig):
    """Optical-flow target family of ``VisionDenseSpec`` (batch key ``flow``).

    Reads the required original-frame ``flow: float[H, W, 2]``, ``(dx, dy)``
    displacements in pixels of that frame (x right, y down). Replay resamples it
    with ``interpolation`` and emits ``map: float32[H, W, 2]`` in model-input pixels
    (scaled per axis, ``dx`` negated under a flip; ``0`` where invalid) and
    ``valid_mask``: source-backed pixels with finite flow.
    """

    name: ClassVar[str] = "flow"
    input_keys: ClassVar[tuple[str, ...]] = ("flow",)

    interpolation: MapInterpolation = "nearest"

    def validate(self) -> Self:
        _check_interpolation(self.interpolation)
        return self

    @property
    def required_input_keys(self) -> tuple[str, ...]:
        return self.input_keys

    @property
    def index_map(self) -> tuple[str, int] | None:
        return None

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        return {"flow": _float_field(sample, "flow", (*image_hw, 2))}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        flow = inputs["flow"]
        # Reducing over the length-2 channel axis is ~40x slower than two strided passes.
        finite = np.isfinite(flow[..., 0]) & np.isfinite(flow[..., 1])
        values, valid = view.vector_map(flow, self.interpolation, finite)
        return {"map": values, "valid_mask": valid}

    def schema(
        self, height: int, width: int
    ) -> tuple[dict[str, ArraySpec | BatchSchema], dict[str, ArraySpec | BatchSchema]]:
        return _map_schema(height, width, 2)


def _camera_matrix(camera: Mapping[str, Any], key: str, size: int) -> np.ndarray:
    value = camera.get(key)
    if value is None:
        raise ValueError(f"camera.{key} is required by the camera target family")
    arr = np.asarray(value)
    if arr.shape != (size, size):
        raise ValueError(
            f"camera.{key} must have shape [{size}, {size}]; got {arr.shape}"
        )
    return _finite_float32(f"camera.{key}", arr)


@dataclass(frozen=True)
class CameraTargetConfig(_SerializableConfig):
    """Camera target family of ``VisionDenseSpec`` (batch key ``camera``).

    Reads the required original-frame ``camera`` mapping: ``intrinsics: float[3, 3]``
    (principal point in continuous pixels, pixel ``c`` covering ``[c, c + 1)``) and,
    with ``extrinsics``, a camera-to-world ``extrinsics: float[4, 4]``. Replay emits
    ``intrinsics: float32[3, 3]`` in model-input pixels and, under a flip, the
    camera-to-world transform of the x-mirrored camera frame that ``boxes_3d`` use.
    """

    name: ClassVar[str] = "camera"
    input_keys: ClassVar[tuple[str, ...]] = ("camera",)

    extrinsics: bool = False

    def validate(self) -> Self:
        if type(self.extrinsics) is not bool:
            raise TypeError("extrinsics must be a bool")
        return self

    @property
    def required_input_keys(self) -> tuple[str, ...]:
        return self.input_keys

    @property
    def index_map(self) -> tuple[str, int] | None:
        return None

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        camera = sample["camera"]
        if not isinstance(camera, Mapping):
            raise TypeError(f"camera must be a mapping; got {type(camera).__name__}")
        unknown = set(camera) - _CAMERA_FIELDS
        if unknown:
            raise ValueError(f"camera has unsupported fields {sorted(unknown)}")
        prepared = {"intrinsics": _camera_matrix(camera, "intrinsics", 3)}
        if self.extrinsics:
            prepared["extrinsics"] = _camera_matrix(camera, "extrinsics", 4)
        return {"camera": prepared}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        camera = inputs["camera"]
        replayed = {"intrinsics": view.intrinsics(camera["intrinsics"])}
        if self.extrinsics:
            replayed["extrinsics"] = view.extrinsics(camera["extrinsics"])
        return replayed

    def schema(
        self, height: int, width: int
    ) -> tuple[dict[str, ArraySpec | BatchSchema], dict[str, ArraySpec | BatchSchema]]:
        host: dict[str, ArraySpec | BatchSchema] = {
            "intrinsics": ArraySpec((None, 3, 3), "float32")
        }
        if self.extrinsics:
            host["extrinsics"] = ArraySpec((None, 4, 4), "float32")
        return host, {}


__all__ = [
    "CameraTargetConfig",
    "DepthTargetConfig",
    "FlowTargetConfig",
]
