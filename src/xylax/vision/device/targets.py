"""Pure-JAX late target index-map expansion for dense target families."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from xylax.core.protocols import OpScope


def _validate_max_targets(max_targets: Any) -> int:
    if (
        isinstance(max_targets, bool)
        or not isinstance(max_targets, int)
        or max_targets < 1
    ):
        raise ValueError(
            f"`max_targets` must be a positive integer, got {max_targets!r}."
        )
    return int(max_targets)


def _validate_key(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"`{name}` must be a non-empty string, got {value!r}.")
    return value


def expand_target_index_map(
    target_index_map: jax.Array,
    max_targets: int,
    *,
    target_valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Expand ``target_index_map`` (``int16[H, W]`` or ``int16[B, H, W]``) to bool masks.

    Indices ``0..max_targets - 1`` activate the corresponding target slot; ``-1`` (void /
    unassigned) and out-of-range indices map to ``False`` across all ``max_targets`` slots.
    When ``target_valid_mask`` is supplied, inactive slots are additionally masked off.
    Returns ``bool[T, H, W]`` for 2D inputs or ``bool[B, T, H, W]`` for 3D inputs.
    """
    capacity = _validate_max_targets(max_targets)
    index_map = jnp.asarray(target_index_map)
    if not jnp.issubdtype(index_map.dtype, jnp.integer):
        raise TypeError(
            f"`target_index_map` must have an integer dtype, got {index_map.dtype}."
        )
    slots = jnp.arange(capacity, dtype=jnp.int32)
    idx32 = index_map.astype(jnp.int32)
    if idx32.ndim == 2:
        masks = idx32[None, :, :] == slots[:, None, None]
        if target_valid_mask is not None:
            valid = jnp.asarray(target_valid_mask, dtype=jnp.bool_)
            masks = masks & valid[:, None, None]
        return masks
    if idx32.ndim == 3:
        masks = idx32[:, None, :, :] == slots[None, :, None, None]
        if target_valid_mask is not None:
            valid = jnp.asarray(target_valid_mask, dtype=jnp.bool_)
            masks = masks & valid[:, :, None, None]
        return masks
    raise ValueError(
        "`target_index_map` must have rank 2 [H, W] or rank 3 [B, H, W]; "
        f"got shape {index_map.shape}."
    )


@dataclass(frozen=True)
class ExpandTargetIndexMapOp:
    """Final per-sample DeviceOp expanding ``batch[targets_key][index_map_key]`` into 4D
    ``batch[targets_key][masks_key]``.

    ``targets_key`` names a dense target family's batch key. Executes at the end of
    ``DeviceStage`` so 4D boolean masks never inflate intermediate HBM, while
    retaining the index map for index-aware losses. Also masks partial-eval sentinel
    rows (``padding_mask == False``) to ``-1`` / all-``False`` so zero-filled
    sentinels never fabricate active slot-0 masks. A top-level ``index_map_key`` is
    expanded into ``batch[targets_key][masks_key]`` as well.
    """

    max_targets: int
    targets_key: str
    index_map_key: str = "target_index_map"
    masks_key: str = "masks"
    cutpoint: str | None = None

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_targets", _validate_max_targets(self.max_targets))
        object.__setattr__(
            self, "targets_key", _validate_key(self.targets_key, "targets_key")
        )
        object.__setattr__(
            self, "index_map_key", _validate_key(self.index_map_key, "index_map_key")
        )
        object.__setattr__(
            self, "masks_key", _validate_key(self.masks_key, "masks_key")
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        targets_obj = batch.get(self.targets_key)
        in_targets = isinstance(targets_obj, Mapping) and (
            self.index_map_key in targets_obj
        )
        in_batch = self.index_map_key in batch
        if not in_targets and not in_batch:
            return dict(batch)

        if in_targets:
            assert isinstance(targets_obj, Mapping)
            raw_index_map = jnp.asarray(targets_obj[self.index_map_key])
        else:
            raw_index_map = jnp.asarray(batch[self.index_map_key])

        index_map = raw_index_map
        padding_mask = batch.get("padding_mask")
        if padding_mask is not None and index_map.ndim == 3:
            valid_rows = jnp.asarray(padding_mask, dtype=jnp.bool_)
            if valid_rows.ndim == 1 and valid_rows.shape[0] == index_map.shape[0]:
                void_val = jnp.asarray(-1, dtype=index_map.dtype)
                index_map = jnp.where(valid_rows[:, None, None], index_map, void_val)

        masks = expand_target_index_map(index_map, self.max_targets)

        out = dict(batch)
        if isinstance(targets_obj, Mapping):
            new_targets = dict(targets_obj)
            if in_targets:
                new_targets[self.index_map_key] = index_map
            new_targets[self.masks_key] = masks
            out[self.targets_key] = new_targets
        else:
            out[self.targets_key] = {self.masks_key: masks}

        if in_batch:
            out[self.index_map_key] = index_map

        return out


__all__ = [
    "ExpandTargetIndexMapOp",
    "expand_target_index_map",
]
