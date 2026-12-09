"""Depth, optical-flow, and camera dense target families (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self, get_args

import numpy as np

from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.specs import _require_bool, _require_float, _require_literal
from xylax.vision.host._targets import (
    _finite_float32,
    _nested_inputs,
    _required_field,
    _TargetFamilyConfig,
)
from xylax.vision.host.decode import decode_mask_payload
from xylax.vision.host.geometry import FamilySchema, MapInterpolation

if TYPE_CHECKING:
    from xylax.vision.host.geometry import SpatialView

_MAP_INTERPOLATIONS: frozenset[str] = frozenset(get_args(MapInterpolation))
_CAMERA_FIELDS = frozenset({"intrinsics", "extrinsics"})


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


def _map_schema(height: int, width: int, *channels: int) -> FamilySchema:
    return {
        "map": ArraySpec((None, height, width, *channels), "float32"),
        "valid_mask": ArraySpec((None, height, width), "bool"),
    }


@dataclass(frozen=True)
class UncertaintyTargetConfig(_TargetFamilyConfig):
    """Replay discrete annotation uncertainty without suppressing semantic supervision."""

    name: ClassVar[str] = "uncertainty"
    input_keys: ClassVar[tuple[str, ...]] = ("uncertainty_mask",)
    required_input_keys: ClassVar[tuple[str, ...]] = ()
    prepare_fields: ClassVar[tuple[str, ...]] = ("levels",)

    levels: tuple[int, ...]

    def validate(self) -> Self:
        levels = tuple(self.levels)
        if not levels or any(type(v) is not int or not 0 <= v <= 255 for v in levels):
            raise ValueError("uncertainty levels must be uint8 values")
        object.__setattr__(self, "levels", levels)
        return self

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        if sample.get("uncertainty_mask") is None:
            return {}
        mask = decode_mask_payload(sample["uncertainty_mask"], dtype="uint8")
        allowed = np.zeros(256, dtype=bool)
        allowed[list(self.levels)] = True
        if mask.shape != image_hw or not allowed[mask].all():
            raise ValueError("uncertainty mask has incorrect dimensions or levels")
        return {"uncertainty_mask": mask}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        mask = inputs.get("uncertainty_mask")
        values = (
            np.zeros(view.source_valid_mask.shape, dtype=np.uint8)
            if mask is None
            else view.categorical(mask, 0)
        )
        return {"map": values, "available": np.bool_(mask is not None)}

    def schema(self, height: int, width: int) -> FamilySchema:
        return {
            "map": ArraySpec((None, height, width), "uint8"),
            "available": ArraySpec((None,), "bool"),
        }


@dataclass(frozen=True)
class DepthTargetConfig(_TargetFamilyConfig):
    """Depth target family of ``VisionDenseSpec`` (batch key ``depth``).

    Reads the required original-frame planar Z-depth ``depth: float[H, W]``.
    Replay resamples it with ``interpolation`` without rescaling values and emits
    ``map: float32[H, W]`` (``0`` where invalid) and ``valid_mask``: source-backed
    pixels whose depth is finite, above ``min_depth``, and at most ``max_depth``
    when set (for ``"bilinear"``, every positively weighted source pixel).
    """

    name: ClassVar[str] = "depth"
    input_keys: ClassVar[tuple[str, ...]] = ("depth",)
    required_input_keys: ClassVar[tuple[str, ...]] = input_keys
    prepare_fields: ClassVar[tuple[str, ...]] = ()

    min_depth: float = 0.0
    max_depth: float | None = None
    interpolation: MapInterpolation = "nearest"

    def validate(self) -> Self:
        min_depth = _require_float("min_depth", self.min_depth, minimum=0.0)
        object.__setattr__(self, "min_depth", min_depth)
        if self.max_depth is not None:
            max_depth = _require_float(
                "max_depth", self.max_depth, minimum=min_depth, strict_min=True
            )
            object.__setattr__(self, "max_depth", max_depth)
        _require_literal("interpolation", self.interpolation, _MAP_INTERPOLATIONS)
        return self

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        return {"depth": _float_field(sample, "depth", image_hw)}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        depth = inputs["depth"]
        valid = depth > self.min_depth
        if self.max_depth is not None:
            valid &= depth <= self.max_depth
        values, valid = view.float_map(
            depth, 0.0, self.interpolation, valid, finite=True
        )
        return {"map": values, "valid_mask": valid}

    def schema(self, height: int, width: int) -> FamilySchema:
        return _map_schema(height, width)


@dataclass(frozen=True)
class FlowTargetConfig(_TargetFamilyConfig):
    """Optical-flow target family of ``VisionDenseSpec`` (batch key ``flow``).

    Reads the required original-frame ``flow: float[H, W, 2]``, ``(dx, dy)``
    displacements in pixels of that frame (x right, y down). Replay resamples it
    with ``interpolation`` and emits ``map: float32[H, W, 2]`` in model-input pixels
    (scaled per axis, ``dx`` negated under a flip; ``0`` where invalid) and
    ``valid_mask``: source-backed pixels with finite flow.
    """

    name: ClassVar[str] = "flow"
    input_keys: ClassVar[tuple[str, ...]] = ("flow",)
    required_input_keys: ClassVar[tuple[str, ...]] = input_keys
    prepare_fields: ClassVar[tuple[str, ...]] = ()

    interpolation: MapInterpolation = "nearest"

    def validate(self) -> Self:
        _require_literal("interpolation", self.interpolation, _MAP_INTERPOLATIONS)
        return self

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        return {"flow": _float_field(sample, "flow", (*image_hw, 2))}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        values, valid = view.vector_map(inputs["flow"], self.interpolation, finite=True)
        return {"map": values, "valid_mask": valid}

    def schema(self, height: int, width: int) -> FamilySchema:
        return _map_schema(height, width, 2)


def _camera_matrix(camera: Mapping[str, Any], key: str, size: int) -> np.ndarray:
    arr = _required_field(camera, "camera", key)
    if arr.shape != (size, size):
        raise ValueError(
            f"camera.{key} must have shape [{size}, {size}]; got {arr.shape}"
        )
    return _finite_float32(f"camera.{key}", arr)


@dataclass(frozen=True)
class CameraTargetConfig(_TargetFamilyConfig):
    """Camera target family of ``VisionDenseSpec`` (batch key ``camera``).

    Reads the required original-frame ``camera`` mapping: ``intrinsics: float[3, 3]``
    (principal point in continuous pixels, pixel ``c`` covering ``[c, c + 1)``) and,
    with ``extrinsics``, a camera-to-world ``extrinsics: float[4, 4]``. Replay emits
    ``intrinsics: float32[3, 3]`` in model-input pixels and, under a flip, the
    camera-to-world transform of the x-mirrored camera frame that ``boxes_3d`` use.
    """

    name: ClassVar[str] = "camera"
    input_keys: ClassVar[tuple[str, ...]] = ("camera",)
    required_input_keys: ClassVar[tuple[str, ...]] = input_keys
    prepare_fields: ClassVar[tuple[str, ...]] = ("extrinsics",)

    extrinsics: bool = False

    def validate(self) -> Self:
        _require_bool("extrinsics", self.extrinsics)
        return self

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        camera = _nested_inputs(sample, "camera", _CAMERA_FIELDS)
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

    def schema(self, height: int, width: int) -> FamilySchema:
        host: dict[str, ArraySpec | BatchSchema] = {
            "intrinsics": ArraySpec((None, 3, 3), "float32")
        }
        if self.extrinsics:
            host["extrinsics"] = ArraySpec((None, 4, 4), "float32")
        return host


__all__ = [
    "CameraTargetConfig",
    "DepthTargetConfig",
    "FlowTargetConfig",
    "UncertaintyTargetConfig",
]
