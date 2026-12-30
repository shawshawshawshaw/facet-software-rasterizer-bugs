"""Snapped points and the samples they cover (contract, 2.2 and 2.3).

Everything here is integer arithmetic in units of 1/256 pixel. Points can lie so far outside the image that
products do not fit into 64 bits, so edges are set up with Python's integers.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SUB = 256
FITS = 1 << 62

Snapped = tuple[int, int]
Rect = tuple[int, int, int, int]
"""Columns and rows ``x0, y0, x1, y1``; the last two are exclusive."""


def samples_within(bounds: tuple[int, int, int, int], limits: Rect) -> Rect:
    """The part of ``limits`` whose samples lie in ``bounds`` (left, top, right, bottom in snapped units)."""
    half = SUB // 2
    return (
        max(limits[0], -((half - bounds[0]) // SUB)),
        max(limits[1], -((half - bounds[1]) // SUB)),
        min(limits[2], (bounds[2] - half) // SUB + 1),
        min(limits[3], (bounds[3] - half) // SUB + 1),
    )


def coverage(points: tuple[Snapped, Snapped, Snapped], rect: Rect) -> NDArray[np.bool_]:
    """Which samples of ``rect`` the triangle covers."""
    a, b, c = points
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    x0, y0, x1, y1 = rect
    if area == 0:
        return np.zeros((y1 - y0, x1 - x0), dtype=np.bool_)
    if area < 0:
        b, c = c, b
    inside = np.ones((y1 - y0, x1 - x0), dtype=np.bool_)
    for p, q in ((a, b), (b, c), (c, a)):
        # The value grows by `right` per unit to the right and by `down` per unit down; positive is inside.
        right, down = p[1] - q[1], q[0] - p[0]
        first = right * (x0 * SUB + SUB // 2 - p[0]) + down * (y0 * SUB + SUB // 2 - p[1])
        if (right > 0 or (right == 0 and down > 0)) == (area > 0):
            first += 1  # samples on this edge belong to the triangle
        largest = abs(first) + SUB * (abs(right) * (x1 - x0) + abs(down) * (y1 - y0))
        kind = np.int64 if largest < FITS else object
        columns = np.arange(x1 - x0, dtype=kind) * (right * SUB)
        rows = np.arange(y1 - y0, dtype=kind) * (down * SUB) + first
        inside &= (rows[:, None] + columns[None, :] > 0).astype(np.bool_)
    return inside
