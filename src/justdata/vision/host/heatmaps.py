"""Bounding-box to dense heatmap encoders (pure NumPy)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def bboxes_to_heatmaps(
    image: Any,
    bboxes: Any,
    labels: Any,
    num_classes: int,
) -> np.ndarray:
    """Convert normalized bounding boxes ``[ymin, xmin, ymax, xmax]`` to binary heatmaps.

    Args:
        image: Image array of shape ``(H, W, C)`` (or ``(H, W)``).
        bboxes: Bounding boxes array of shape ``(N, 4)``, normalized coordinates.
        labels: Class labels array of shape ``(N,)``.
        num_classes: Total number of classes.

    Returns:
        Float32 heatmap array of shape ``(H, W, num_classes)`` in ``[0, 1]``.
    """
    img = np.asarray(image)
    if img.ndim < 2:
        raise ValueError(f"image must have rank >= 2; got shape {img.shape}.")
    height, width = int(img.shape[0]), int(img.shape[1])
    boxes = np.asarray(bboxes, dtype=np.float32)
    lbls = np.asarray(labels, dtype=np.int32)
    n_classes = int(num_classes)
    if n_classes <= 0:
        raise ValueError(f"num_classes must be positive; got {n_classes}.")

    heatmaps = np.zeros((height, width, n_classes), dtype=np.float32)
    if boxes.size == 0:
        return heatmaps
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"bboxes must have shape (N, 4); got {boxes.shape}.")
    if lbls.ndim != 1 or lbls.shape[0] != boxes.shape[0]:
        raise ValueError(
            f"labels shape {lbls.shape} must match bboxes count {boxes.shape[0]}."
        )

    for idx in range(boxes.shape[0]):
        bbox = boxes[idx]
        label = int(lbls[idx])
        if not 0 <= label < n_classes:
            raise ValueError(f"label {label} out of range for num_classes={n_classes}.")
        y1 = max(0, int(math.floor(float(bbox[0]) * height)))
        x1 = max(0, int(math.floor(float(bbox[1]) * width)))
        y2 = min(height, int(math.ceil(float(bbox[2]) * height)))
        x2 = min(width, int(math.ceil(float(bbox[3]) * width)))
        if y1 < y2 and x1 < x2:
            heatmaps[y1:y2, x1:x2, label] += 1.0

    return np.clip(heatmaps, np.float32(0.0), np.float32(1.0))


def bboxes_to_gaussian_heatmaps(
    image: Any,
    bboxes: Any,
    labels: Any,
    num_classes: int,
) -> np.ndarray:
    """Convert normalized bounding boxes to box-confined Gaussian heatmaps.

    Args:
        image: Image array of shape ``(H, W, C)`` (or ``(H, W)``).
        bboxes: Bounding boxes array of shape ``(N, 4)``, normalized coordinates.
        labels: Class labels array of shape ``(N,)``.
        num_classes: Total number of classes.

    Returns:
        Float32 Gaussian heatmap array of shape ``(H, W, num_classes)``.
    """
    img = np.asarray(image)
    if img.ndim < 2:
        raise ValueError(f"image must have rank >= 2; got shape {img.shape}.")
    height, width = int(img.shape[0]), int(img.shape[1])
    boxes = np.asarray(bboxes, dtype=np.float32)
    lbls = np.asarray(labels, dtype=np.int32)
    n_classes = int(num_classes)
    if n_classes <= 0:
        raise ValueError(f"num_classes must be positive; got {n_classes}.")

    heatmaps = np.zeros((height, width, n_classes), dtype=np.float32)
    if boxes.size == 0:
        return heatmaps
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"bboxes must have shape (N, 4); got {boxes.shape}.")
    if lbls.ndim != 1 or lbls.shape[0] != boxes.shape[0]:
        raise ValueError(
            f"labels shape {lbls.shape} must match bboxes count {boxes.shape[0]}."
        )

    y_grid, x_grid = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    epsilon = np.float32(1e-6)

    for idx in range(boxes.shape[0]):
        bbox = boxes[idx]
        label = int(lbls[idx])
        if not 0 <= label < n_classes:
            raise ValueError(f"label {label} out of range for num_classes={n_classes}.")
        y1 = np.float32(bbox[0]) * np.float32(height)
        x1 = np.float32(bbox[1]) * np.float32(width)
        y2 = np.float32(bbox[2]) * np.float32(height)
        x2 = np.float32(bbox[3]) * np.float32(width)

        center_y = (y1 + y2) / np.float32(2.0)
        center_x = (x1 + x2) / np.float32(2.0)
        box_height = np.maximum(y2 - y1, np.float32(1.0))
        box_width = np.maximum(x2 - x1, np.float32(1.0))
        sigma_y = box_height / np.float32(4.0)
        sigma_x = box_width / np.float32(4.0)

        squared_dist_y = np.square(y_grid - center_y)
        squared_dist_x = np.square(x_grid - center_x)
        gaussian = np.exp(
            np.float32(-0.5)
            * (
                squared_dist_y / (np.square(sigma_y) + epsilon)
                + squared_dist_x / (np.square(sigma_x) + epsilon)
            )
        ).astype(np.float32, copy=False)

        mask = (y_grid >= y1) & (y_grid <= y2) & (x_grid >= x1) & (x_grid <= x2)
        masked_gaussian = np.where(mask, gaussian, np.float32(0.0))
        heatmaps[:, :, label] = np.maximum(heatmaps[:, :, label], masked_gaussian)

    return heatmaps


__all__ = ["bboxes_to_gaussian_heatmaps", "bboxes_to_heatmaps"]
