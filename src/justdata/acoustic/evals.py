"""Pure-NumPy acoustic evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _as_class_indices(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim > 1:
        return np.argmax(arr, axis=-1)
    return arr.astype(np.int64)


def macro_classwise_accuracy(
    y_true: Any,
    y_pred: Any,
    num_classes: int = 10,
) -> float:
    true = _as_class_indices(y_true)
    pred = _as_class_indices(y_pred)

    class_acc: list[float] = []
    for class_id in range(num_classes):
        mask = true == class_id
        if np.any(mask):
            class_acc.append(float(np.mean(pred[mask] == class_id)))
    if not class_acc:
        return 0.0
    return float(np.mean(class_acc))


def _group_accuracy(
    y_true: Any,
    y_pred: Any,
    groups: Sequence[Any],
) -> dict[Any, float]:
    true = _as_class_indices(y_true)
    pred = _as_class_indices(y_pred)
    group_values = np.asarray(groups)
    result: dict[Any, float] = {}
    for group in sorted(set(group_values.tolist()), key=str):
        mask = group_values == group
        result[group] = float(np.mean(pred[mask] == true[mask]))
    return result


def per_device_accuracy(
    y_true: Any,
    y_pred: Any,
    devices: Sequence[Any],
) -> dict[Any, float]:
    return _group_accuracy(y_true, y_pred, devices)


def per_scene_accuracy(
    y_true: Any,
    y_pred: Any,
    scenes: Sequence[Any],
) -> dict[Any, float]:
    return _group_accuracy(y_true, y_pred, scenes)


def confusion_matrix(
    y_true: Any,
    y_pred: Any,
    num_classes: int = 10,
) -> np.ndarray:
    true = _as_class_indices(y_true).reshape(-1)
    pred = _as_class_indices(y_pred).reshape(-1)
    n = min(true.size, pred.size)
    true, pred = true[:n], pred[:n]
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid = (true >= 0) & (true < num_classes) & (pred >= 0) & (pred < num_classes)
    if np.any(valid):
        np.add.at(matrix, (true[valid], pred[valid]), 1)
    return matrix


__all__ = [
    "confusion_matrix",
    "macro_classwise_accuracy",
    "per_device_accuracy",
    "per_scene_accuracy",
]
