"""Snapped triangles, the samples they cover and the weights of their corners."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .matrix import Array

SUB = 256
GUARD = 1 << 23
"""Snapped coordinates stay within +-GUARD, so that products of two of them always fit into 64 bits."""

Rect = tuple[int, int, int, int]
"""Columns and rows ``x0, y0, x1, y1``; the last two are exclusive."""


def snap(pixels: Array) -> NDArray[np.int64]:
    """Pixel coordinates in units of 1/256 pixel."""
    snapped: NDArray[np.int64] = np.clip(np.rint(pixels * SUB), -GUARD, GUARD).astype(np.int64)
    return snapped


def signed_area(points: NDArray[np.int64]) -> int:
    """Twice the area; negative if the corners appear counter-clockwise (rows count downwards)."""
    (ax, ay), (bx, by), (cx, cy) = points
    return int((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))


def sample_box(points: NDArray[np.int64], limits: Rect) -> Rect:
    """The part of ``limits`` that can hold samples of the triangle."""
    left, top = (points.min(axis=0) // SUB).tolist()
    right, bottom = (points.max(axis=0) // SUB + 1).tolist()
    return max(limits[0], left), max(limits[1], top), min(limits[2], right), min(limits[3], bottom)


def weights(points: NDArray[np.int64], box: Rect) -> tuple[NDArray[np.bool_], Array]:
    """Which samples of ``box`` are covered, and the weights of the three corners at each sample.

    The weight of a corner is the edge function of the opposite edge, divided by the area. A sample on an edge
    belongs to the triangle if that edge is a top or a left one.
    """
    x0, y0, x1, y1 = box
    area = signed_area(points)
    x = np.arange(x0, x1, dtype=np.int64)[None, :] * SUB + SUB // 2
    y = np.arange(y0, y1, dtype=np.int64)[:, None] * SUB + SUB // 2
    inside = np.ones((y1 - y0, x1 - x0), dtype=np.bool_)
    result = np.empty((3, y1 - y0, x1 - x0))
    for i in range(3):
        (px, py), (qx, qy) = points[(i + 1) % 3], points[(i + 2) % 3]
        value = (qx - px) * (y - py) - (qy - py) * (x - px)
        top_left = qy < py or (qy == py and qx > px)
        if area < 0:
            value = -value
        inside &= (value >= 0) if top_left else (value > 0)
        result[i] = value / abs(area)
    return inside, result
