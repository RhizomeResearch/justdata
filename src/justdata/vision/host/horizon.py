"""Horizon-line geometry for scene-aware corruptions and compositing (pure NumPy)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class Horizon:
    """A straight horizon line and, optionally, the camera that sees it.

    ``left_row`` and ``right_row`` are the line's rows at the left (``x = 0``)
    and right (``x = width``) image edges, in pixels of the image it is used
    with; pixel centres sit at ``row + 0.5``. Rows may fall outside the image.
    ``camera_height_m`` above the water and ``focal_length_px`` (in pixels of the
    same image) are needed only for distance estimates on flat water.
    """

    left_row: float
    right_row: float
    camera_height_m: float | None = None
    focal_length_px: float | None = None

    def __post_init__(self) -> None:
        for field in ("left_row", "right_row"):
            value = getattr(self, field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Horizon {field} must be a finite number.")
        if self.camera_height_m is None and self.focal_length_px is None:
            return
        if self.camera_height_m is None or self.focal_length_px is None:
            raise ValueError(
                "Horizon camera_height_m and focal_length_px must be given together."
            )
        for value in (self.camera_height_m, self.focal_length_px):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not (math.isfinite(value) and value > 0)
            ):
                raise ValueError(
                    "Horizon camera_height_m and focal_length_px must be finite and "
                    "positive."
                )

    def to_dict(self) -> dict[str, float | None]:
        """Serialize horizon geometry to plain float/None JSON-safe fields."""
        return {
            "left_row": float(self.left_row),
            "right_row": float(self.right_row),
            "camera_height_m": (
                None if self.camera_height_m is None else float(self.camera_height_m)
            ),
            "focal_length_px": (
                None if self.focal_length_px is None else float(self.focal_length_px)
            ),
        }


def horizon_coordinates(
    rows: Sequence[float] | np.ndarray,
    width: int | float | np.ndarray,
    x: int | float | np.ndarray,
    y: int | float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(below, along)`` for points ``(x, y)`` in continuous pixel coordinates.

    ``rows`` holds the line's rows at ``x = 0`` and ``x = width``. ``below`` is
    the signed perpendicular distance below the line (positive under it) and
    ``along`` the offset along the line from the image's centre column.
    """
    rows_arr = np.asarray(rows, dtype=np.float32)
    if rows_arr.shape != (2,):
        raise ValueError(f"rows must have shape (2,); got {rows_arr.shape}.")
    width_f = np.asarray(width, dtype=np.float32)
    x_arr = np.asarray(x, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    rise = rows_arr[1] - rows_arr[0]
    norm = np.sqrt(np.square(width_f) + np.square(rise))
    dx = x_arr - np.float32(0.5) * width_f
    dy = y_arr - np.float32(0.5) * (rows_arr[0] + rows_arr[1])
    below = (dy * width_f - dx * rise) / norm
    along = (dx * width_f + dy * rise) / norm
    return (
        np.asarray(below, dtype=np.float32),
        np.asarray(along, dtype=np.float32),
    )


def horizon_pixel_coordinates(
    rows: Sequence[float] | np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """``horizon_coordinates`` evaluated at every ``[H, W]`` pixel centre."""
    h, w = int(height), int(width)
    y = np.arange(h, dtype=np.float32) + np.float32(0.5)
    x = np.arange(w, dtype=np.float32) + np.float32(0.5)
    grid_y, grid_x = np.meshgrid(y, x, indexing="ij")
    return horizon_coordinates(rows, w, grid_x, grid_y)


__all__ = ["Horizon", "horizon_coordinates", "horizon_pixel_coordinates"]
