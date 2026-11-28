"""Shared JAX-free DCASE 2025 Task 1 acoustic scene class constants."""

from __future__ import annotations

DCASE_CLASSES: tuple[str, ...] = (
    "airport",
    "shopping_mall",
    "metro_station",
    "street_pedestrian",
    "public_square",
    "street_traffic",
    "tram",
    "bus",
    "metro",
    "park",
)

__all__ = ["DCASE_CLASSES"]
