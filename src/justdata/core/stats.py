from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import tensorflow as tf
from loguru import logger

from justdata.core.metadata import apply_metadata_mode, get_metadata_value, python_value

_LAYOUT_AXIS_MAPS: dict[str, dict[str, int]] = {
    "bt": {"batch": 0, "time": 1},
    "btc": {"batch": 0, "time": 1, "channel": 2},
    "btf": {"batch": 0, "time": 1, "frequency": 2, "freq": 2},
    "bft": {"batch": 0, "frequency": 1, "freq": 1, "time": 2},
    "bcft": {"batch": 0, "channel": 1, "frequency": 2, "freq": 2, "time": 3},
    "btfc": {"batch": 0, "time": 1, "frequency": 2, "freq": 2, "channel": 3},
    "bhwc": {"batch": 0, "height": 1, "width": 2, "channel": 3},
    "bchw": {"batch": 0, "channel": 1, "height": 2, "width": 3},
}


def resolve_batch_axes(
    axes: Sequence[str | int],
    ndim: int,
    *,
    layout: str | None = None,
) -> tuple[int, ...]:
    """Resolve integer or named reduction axes on a batched ``[N, ...]`` array.

    Batch axis ``0`` is always included so reduction aggregates across batch rows.
    """
    if ndim < 1:
        raise ValueError(f"Batched feature array must have ndim >= 1; got ndim={ndim}.")

    layout_map: dict[str, int] | None = None
    if layout is not None:
        if layout not in _LAYOUT_AXIS_MAPS:
            raise ValueError(
                f"Unknown feature layout {layout!r}; expected one of {sorted(_LAYOUT_AXIS_MAPS)}."
            )
        if len(layout) != ndim:
            raise ValueError(
                f"Feature array ndim ({ndim}) does not match layout {layout!r} (rank {len(layout)})."
            )
        layout_map = _LAYOUT_AXIS_MAPS[layout]

    resolved: set[int] = {0}
    for axis in axes:
        if isinstance(axis, bool):
            raise TypeError(f"Feature axis must be int or str; got bool {axis!r}.")
        if isinstance(axis, int):
            idx = axis if axis >= 0 else ndim + axis
            if not 0 <= idx < ndim:
                raise ValueError(
                    f"Feature axis {axis} is out of bounds for array of ndim {ndim}."
                )
            resolved.add(idx)
        elif isinstance(axis, str):
            if layout_map is not None:
                if axis not in layout_map:
                    raise ValueError(
                        f"Unknown feature axis {axis!r} for layout {layout!r}."
                    )
                resolved.add(layout_map[axis])
            elif axis == "batch":
                resolved.add(0)
            elif axis == "time":
                if ndim < 2:
                    raise ValueError("Named axis 'time' requires ndim >= 2.")
                resolved.add(1)
            elif axis in {"frequency", "freq"}:
                if ndim < 2:
                    raise ValueError(f"Named axis {axis!r} requires ndim >= 2.")
                resolved.add(2 if ndim > 2 else 1)
            elif axis == "channel":
                if ndim < 2:
                    raise ValueError("Named axis 'channel' requires ndim >= 2.")
                resolved.add(ndim - 1)
            else:
                raise ValueError(f"Unknown feature axis: {axis!r}.")
        else:
            raise TypeError(
                f"Feature axis must be int or str; got {type(axis).__name__}."
            )
    return tuple(sorted(resolved))


class WelfordAccumulator:
    """Pure-NumPy ``float64`` Chan/Welford population moments over ``[N_g, ...]`` batches."""

    def __init__(
        self,
        axes: Sequence[str | int] = (0,),
        *,
        feature_key: str = "features",
        layout: str | None = None,
    ) -> None:
        self.axes: tuple[str | int, ...] = tuple(axes)
        self.feature_key = feature_key
        self.layout = layout
        self._count: int = 0
        self._mean: np.ndarray | np.float64 | None = None
        self._m2: np.ndarray | np.float64 | None = None
        self._remaining_shape: tuple[int, ...] | None = None

    @property
    def count(self) -> int:
        return self._count

    def update(self, batch: np.ndarray) -> None:
        """Merge one rank-preserving ``[N_g, ...]`` valid-row batch without mutating it."""
        arr = np.asarray(batch)
        reduce_axes = resolve_batch_axes(self.axes, arr.ndim, layout=self.layout)
        remaining_axes = [axis for axis in range(arr.ndim) if axis not in reduce_axes]
        remaining_shape = tuple(arr.shape[axis] for axis in remaining_axes)
        if (
            self._remaining_shape is not None
            and self._remaining_shape != remaining_shape
        ):
            raise ValueError(
                f"Inconsistent feature shape across batches: expected reduced shape "
                f"{self._remaining_shape}, got {remaining_shape}."
            )
        self._remaining_shape = remaining_shape

        reduce_size = int(
            np.prod([arr.shape[axis] for axis in reduce_axes], dtype=np.int64)
        )
        if reduce_size == 0:
            return

        moved = np.moveaxis(arr, [*reduce_axes, *remaining_axes], range(arr.ndim))
        observations = np.asarray(
            moved.reshape((reduce_size, *remaining_shape)), dtype=np.float64
        )
        count_b, mean_b, m2_b = _partial_state(observations)
        if count_b == 0:
            return
        if self._count == 0:
            self._count = count_b
            self._mean = mean_b
            self._m2 = m2_b
            return

        assert self._mean is not None and self._m2 is not None
        assert mean_b is not None and m2_b is not None
        count_a = self._count
        count = count_a + count_b
        delta = mean_b - self._mean
        self._mean = self._mean + delta * count_b / count
        self._m2 = self._m2 + m2_b + delta * delta * count_a * count_b / count
        self._count = count

    def merge(self, other: WelfordAccumulator) -> None:
        """Merge another ``WelfordAccumulator`` using Chan's parallel update."""
        if not isinstance(other, WelfordAccumulator):
            raise TypeError("other must be a WelfordAccumulator.")
        if other._count == 0:
            return
        if (
            self._remaining_shape is not None
            and other._remaining_shape is not None
            and self._remaining_shape != other._remaining_shape
        ):
            raise ValueError(
                f"Cannot merge accumulators with different shapes: "
                f"{self._remaining_shape} vs {other._remaining_shape}."
            )
        if self._count == 0:
            self._count = other._count
            self._mean = (
                None if other._mean is None else np.array(other._mean, copy=True)
            )
            self._m2 = None if other._m2 is None else np.array(other._m2, copy=True)
            self._remaining_shape = other._remaining_shape
            return

        assert self._mean is not None and self._m2 is not None
        assert other._mean is not None and other._m2 is not None
        count_a = self._count
        count_b = other._count
        count = count_a + count_b
        delta = other._mean - self._mean
        self._mean = self._mean + delta * count_b / count
        self._m2 = self._m2 + other._m2 + delta * delta * count_a * count_b / count
        self._count = count

    def finalize(self) -> dict[str, Any]:
        """Return ``float32`` population mean/std and metadata dictionary."""
        count = int(self._count)
        if count == 0:
            shape = self._remaining_shape or ()
            mean = np.zeros(shape, dtype=np.float64)
            variance = np.zeros(shape, dtype=np.float64)
        else:
            assert self._mean is not None and self._m2 is not None
            mean = np.asarray(self._mean, dtype=np.float64)
            variance = np.maximum(np.asarray(self._m2, dtype=np.float64) / count, 0.0)
        return {
            "mean": np.asarray(mean, dtype=np.float32),
            "std": np.asarray(np.sqrt(variance), dtype=np.float32),
            "count": count,
            "axes": self.axes,
            "feature_key": self.feature_key,
        }


def accumulate_batch_stats(
    batches: Iterable[Mapping[Any, np.ndarray] | tuple[Any, np.ndarray] | np.ndarray]
    | np.ndarray,
    *,
    axes: Sequence[str | int] = (0,),
    feature_key: str = "features",
    layout: str | None = None,
) -> dict[Any, dict[str, Any]]:
    """Accumulate pure-NumPy ``float64`` stats over grouped ``[N_g, ...]`` valid-row batches."""
    accumulators: dict[Any, WelfordAccumulator] = {}

    def _get(group_key: Any) -> WelfordAccumulator:
        acc = accumulators.get(group_key)
        if acc is None:
            acc = WelfordAccumulator(
                axes=axes,
                feature_key=feature_key,
                layout=layout,
            )
            accumulators[group_key] = acc
        return acc

    items: Iterable[Mapping[Any, np.ndarray] | tuple[Any, np.ndarray] | np.ndarray] = (
        (batches,) if isinstance(batches, np.ndarray) else batches
    )
    for item in items:
        if isinstance(item, Mapping):
            for group_key, array in item.items():
                _get(group_key).update(array)
        elif isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(
                    "Tuple batch entries must be (group_key, array) pairs."
                )
            group_key, array = item
            _get(group_key).update(array)
        else:
            _get("all").update(item)

    return {group_key: acc.finalize() for group_key, acc in accumulators.items()}


def make_stats_iterator(
    dataset: tf.data.Dataset,
    *,
    groupby: str | list[str] | None = None,
    batch_size: int,
    deterministic: bool = True,
    augment: bool = False,
    metadata_mode: Literal["full", "numeric_only", "none"] = "numeric_only",
):
    if augment:
        logger.warning(
            "Statistics iterator requested augment=True; no augmentation is applied."
        )
    if metadata_mode not in {"full", "numeric_only", "none"}:
        raise ValueError(
            "metadata_mode must be one of 'full', 'numeric_only', or 'none'."
        )

    options = tf.data.Options()
    options.deterministic = deterministic
    ds = dataset.with_options(options)
    if metadata_mode != "full":
        ds = ds.map(
            lambda sample: _apply_stats_metadata_mode(
                sample, metadata_mode=metadata_mode, groupby=groupby
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=deterministic,
        )
    ds = ds.batch(batch_size)
    return ds.as_numpy_iterator()


def _apply_stats_metadata_mode(
    sample: dict,
    *,
    metadata_mode: Literal["full", "numeric_only", "none"],
    groupby: str | list[str] | None,
) -> dict:
    result = apply_metadata_mode(sample, metadata_mode)
    if metadata_mode != "numeric_only" or groupby is None:
        return result

    metadata = sample.get("metadata")
    if not isinstance(metadata, dict):
        return result

    keys = (groupby,) if isinstance(groupby, str) else tuple(groupby)
    grouping_metadata = {key: metadata[key] for key in keys if key in metadata}
    if not grouping_metadata:
        return result

    result = dict(result)
    result["metadata"] = {**result.get("metadata", {}), **grouping_metadata}
    return result


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _axis_index(axis: str | int, rank: int) -> int:
    if isinstance(axis, int):
        return axis if axis >= 0 else rank + axis
    if axis == "time":
        return 0
    if axis in {"frequency", "freq"}:
        return 1 if rank > 1 else 0
    if axis == "channel":
        return rank - 1
    raise ValueError(f"Unknown feature axis: {axis!r}.")


def _observations(features: np.ndarray, axes: tuple[str | int, ...]) -> np.ndarray:
    if not axes:
        return features.reshape((1,) + features.shape)

    rank = features.ndim
    reduce_axes = sorted({_axis_index(axis, rank) for axis in axes})
    remaining_axes = [axis for axis in range(rank) if axis not in reduce_axes]
    moved = np.moveaxis(features, reduce_axes + remaining_axes, range(rank))
    reduce_size = int(
        np.prod([features.shape[axis] for axis in reduce_axes], dtype=np.int64)
    )
    remaining_shape = tuple(features.shape[axis] for axis in remaining_axes)
    return moved.reshape((reduce_size,) + remaining_shape)


def _group_value(metadata: dict, groupby: str | list[str] | None) -> Any:
    if groupby is None:
        return "all"
    if isinstance(groupby, str):
        return python_value(metadata.get(groupby))
    return tuple(python_value(metadata.get(key)) for key in groupby)


def _hashable_group_value(value: Any) -> Any:
    value = python_value(value)
    if isinstance(value, list):
        return tuple(_hashable_group_value(child) for child in value)
    return value


def _iter_group_feature_pairs(
    dataset,
    *,
    groupby: str | list[str] | None,
    feature_key: str,
):
    for sample in dataset:
        features = _to_numpy(sample[feature_key])
        metadata = sample.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        group_value = _group_value(metadata, groupby)
        if isinstance(group_value, list):
            group_value = tuple(group_value)

        batched_group = None
        if groupby is not None:
            keys = (groupby,) if isinstance(groupby, str) else tuple(groupby)
            values = [python_value(get_metadata_value(sample, key)) for key in keys]
            if values and all(hasattr(np.asarray(value), "shape") for value in values):
                arrays = [np.asarray(value) for value in values]
                if features.ndim > 0 and all(
                    array.shape[:1] == features.shape[:1] for array in arrays
                ):
                    batched_group = (
                        arrays[0] if len(arrays) == 1 else list(zip(*arrays))
                    )

        if batched_group is not None:
            for idx, value in enumerate(batched_group):
                yield _hashable_group_value(value), features[idx]
        else:
            yield group_value, features


def _partial_state(
    observations: np.ndarray,
) -> tuple[int, np.float64 | np.ndarray | None, np.float64 | np.ndarray | None]:
    count = int(observations.shape[0])
    if count == 0:
        return 0, None, None

    mean = np.mean(observations, axis=0, dtype=np.float64)
    centered = observations - mean
    np.multiply(centered, centered, out=centered)
    m2 = np.sum(centered, axis=0, dtype=np.float64)
    return count, mean, m2


def _merge_partial_state(
    state: dict[str, Any],
    count_b: int,
    mean_b: np.float64 | np.ndarray | None,
    m2_b: np.float64 | np.ndarray | None,
) -> None:
    if count_b == 0:
        return
    if state["count"] == 0:
        state["count"] = count_b
        state["mean"] = mean_b
        state["m2"] = m2_b
        return

    count_a = state["count"]
    count = count_a + count_b
    delta = mean_b - state["mean"]
    state["mean"] = state["mean"] + delta * count_b / count
    state["m2"] = state["m2"] + m2_b + delta * delta * count_a * count_b / count
    state["count"] = count


def compute_feature_stats(
    dataset,
    axes: tuple[str | int, ...] = ("time",),
    groupby: str | list[str] | None = "device",
    feature_key: str = "inputs",
) -> dict:
    states: dict[Any, dict[str, Any]] = {}
    axes = tuple(axes)

    for group_value, features in _iter_group_feature_pairs(
        dataset,
        groupby=groupby,
        feature_key=feature_key,
    ):
        observations = _observations(np.asarray(features, dtype=np.float64), axes)
        state = states.setdefault(
            group_value,
            {"count": 0, "mean": None, "m2": None},
        )
        _merge_partial_state(state, *_partial_state(observations))

    result = {}
    for group_value, state in states.items():
        count = int(state["count"])
        mean = state["mean"] if state["mean"] is not None else np.asarray(0.0)
        variance = state["m2"] / count if count else np.zeros_like(mean)
        result[group_value] = {
            "mean": tf.convert_to_tensor(mean, dtype=tf.float32),
            "std": tf.convert_to_tensor(np.sqrt(variance), dtype=tf.float32),
            "count": count,
            "axes": axes,
            "feature_key": feature_key,
        }
    return result


__all__ = [
    "WelfordAccumulator",
    "accumulate_batch_stats",
    "compute_feature_stats",
    "make_stats_iterator",
    "resolve_batch_axes",
]
