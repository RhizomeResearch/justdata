"""Ordered pure-JAX device stage composition with per-op coordinate-folded PRNG."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, get_args

import jax
import jax.numpy as jnp

from justdata.core.protocols import DeviceOp, OpScope
from justdata.jax.prng import fold_batch_key, fold_sample_keys, require_key

_VALID_SCOPES = frozenset(get_args(OpScope))


def _op_name(op: DeviceOp) -> str:
    name = getattr(op, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(op).__name__


def _infer_batch_size(batch: dict[str, Any]) -> int:
    for leaf in jax.tree_util.tree_leaves(batch):
        arr = jnp.asarray(leaf)
        if arr.ndim >= 1:
            return int(arr.shape[0])
    raise ValueError(
        "Cannot infer batch size for per_sample DeviceOp: batch has no rank >= 1 leaves."
    )


@dataclass(frozen=True)
class DeviceStage:
    """Ordered tuple of pure batch-level ``DeviceOp``s satisfying ``DeviceTransform``.

    Each stochastic op receives an independent ``op_index``-folded PRNG stream:
    - ``scope == "per_sample"`` receives ``Key[B]`` from ``fold_sample_keys``.
    - ``scope == "per_batch"`` receives a scalar batch key from ``fold_batch_key``.
    """

    ops: tuple[DeviceOp, ...] = ()
    op_index_offset: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.ops, (str, bytes)) or not isinstance(self.ops, Sequence):
            raise TypeError("DeviceStage.ops must be a sequence of DeviceOp callables.")
        if (
            isinstance(self.op_index_offset, bool)
            or not isinstance(self.op_index_offset, int)
            or self.op_index_offset < 0
        ):
            raise ValueError(
                f"DeviceStage.op_index_offset must be a non-negative int, got {self.op_index_offset!r}."
            )

        normalized = tuple(self.ops)
        seen_cutpoints: set[str] = set()
        for idx, op in enumerate(normalized):
            if not callable(op):
                raise TypeError(f"DeviceStage.ops[{idx}] must be callable.")
            scope = getattr(op, "scope", None)
            if scope not in _VALID_SCOPES:
                raise TypeError(
                    f"DeviceStage.ops[{idx}] must declare scope in {sorted(_VALID_SCOPES)}, "
                    f"got {scope!r}."
                )
            if not isinstance(getattr(op, "is_stochastic", None), bool):
                raise TypeError(
                    f"DeviceStage.ops[{idx}] must declare boolean `is_stochastic`."
                )
            cutpoint = getattr(op, "cutpoint", None)
            if cutpoint is not None:
                if not isinstance(cutpoint, str) or not cutpoint:
                    raise ValueError(
                        f"DeviceStage.ops[{idx}].cutpoint must be a non-empty string or None, "
                        f"got {cutpoint!r}."
                    )
                if cutpoint in seen_cutpoints:
                    raise ValueError(
                        f"Duplicate DeviceStage cutpoint tag: {cutpoint!r}."
                    )
                seen_cutpoints.add(cutpoint)
        object.__setattr__(self, "ops", normalized)

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self) -> Iterator[DeviceOp]:
        return iter(self.ops)

    @property
    def is_stochastic(self) -> bool:
        return any(op.is_stochastic for op in self.ops)

    @property
    def stochastic_op_names(self) -> tuple[str, ...]:
        return tuple(_op_name(op) for op in self.ops if op.is_stochastic)

    @property
    def cutpoints(self) -> tuple[str, ...]:
        return tuple(op.cutpoint for op in self.ops if op.cutpoint is not None)

    def cutpoint_index(self, cutpoint: str) -> int:
        """Return the 0-based index of the op tagged with ``cutpoint``."""
        if not isinstance(cutpoint, str) or not cutpoint:
            raise ValueError(
                f"`cutpoint` must be a non-empty string, got {cutpoint!r}."
            )
        for idx, op in enumerate(self.ops):
            if op.cutpoint == cutpoint:
                return idx
        raise ValueError(
            f"Cutpoint {cutpoint!r} not found in DeviceStage; "
            f"available cutpoints: {list(self.cutpoints)}."
        )

    def prefix_through(self, cutpoint: str | None) -> DeviceStage:
        """Return the prefix stage up to and including ``cutpoint`` (or full stage if None)."""
        if cutpoint is None:
            return self
        idx = self.cutpoint_index(cutpoint)
        return DeviceStage(
            self.ops[: idx + 1],
            op_index_offset=self.op_index_offset,
        )

    def suffix_after(self, cutpoint: str | None) -> DeviceStage:
        """Return the suffix stage strictly after ``cutpoint`` preserving ``op_index``."""
        if cutpoint is None:
            return self
        idx = self.cutpoint_index(cutpoint)
        return DeviceStage(
            self.ops[idx + 1 :],
            op_index_offset=self.op_index_offset + idx + 1,
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: jax.Array | None = None,
    ) -> dict[str, Any]:
        base_key = (
            require_key(key, self.stochastic_op_names) if self.is_stochastic else key
        )
        current = batch
        for local_idx, op in enumerate(self.ops):
            if not op.is_stochastic:
                current = op(current, None)
                continue

            assert base_key is not None
            op_index = self.op_index_offset + local_idx
            epoch = current.get("epoch", 0)
            view = current.get("view", 0)
            if op.scope == "per_sample":
                global_record_index = current.get("global_record_index")
                if global_record_index is None:
                    global_record_index = jnp.arange(
                        _infer_batch_size(current), dtype=jnp.int32
                    )
                repetition_index = current.get("repetition_index")
                op_key = fold_sample_keys(
                    base_key,
                    epoch,
                    view,
                    global_record_index,
                    repetition_index,
                    op_index,
                )
            else:
                batch_index = current.get("batch_index", 0)
                op_key = fold_batch_key(
                    base_key,
                    epoch,
                    view,
                    batch_index,
                    shard_id=0,
                    op_index=op_index,
                )
            current = op(current, op_key)
        return current


__all__ = ["DeviceStage"]
