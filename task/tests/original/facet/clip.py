"""Cutting triangles at the near plane."""

from __future__ import annotations

import numpy as np

from .matrix import Array

W = 2
"""The column that holds the distance in a row ``x, y, w, attributes...``."""


def cut(corners: Array, near: float) -> list[Array]:
    """The part of a triangle with ``w >= near`` as 0, 1 or 2 triangles.

    A corner is a row ``x, y, w, attributes...``. All columns are linear in eye space, so a point on an edge
    is a weighted mean of whole rows.
    """
    inside = corners[:, W] >= near
    if inside.all():
        return [corners]
    points: list[Array] = []
    for i in range(3):
        k = (i + 1) % 3
        if inside[i]:
            points.append(corners[i])
        if inside[i] and not inside[k]:
            points.append(_towards(corners[i], corners[k], near))
        elif inside[k] and not inside[i]:
            points.append(_towards(corners[k], corners[i], near))
    return [np.stack([points[0], points[i], points[i + 1]]) for i in range(1, len(points) - 1)]


def _towards(kept: Array, lost: Array, near: float) -> Array:
    """The point where the edge from a corner that is kept to one that is not meets the near plane."""
    t = (kept[W] - near) / (kept[W] - lost[W])
    point: Array = kept + t * (lost - kept)
    return point
