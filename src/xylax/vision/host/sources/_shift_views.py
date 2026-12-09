"""SHIFT camera view names, importable without the SHIFT adapter.

The dataset catalog lists one ``shift:<view>`` entry per view at ``xylax.vision``
import time, while the adapter itself loads only when a ``shift:`` URI is resolved.
"""

from __future__ import annotations

from typing import Literal

ShiftView = Literal[
    "front", "left_stereo", "left_45", "left_90", "right_45", "right_90"
]

__all__ = ["ShiftView"]
