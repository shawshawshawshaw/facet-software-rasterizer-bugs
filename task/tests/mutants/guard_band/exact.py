"""Eye space and screen in integers, so that every decision is exact (contract, 1.5)."""

from __future__ import annotations

import numpy as np

from .matrix import Array
from .raster import SUB, Snapped

Point = tuple[int, int, int]
"""``x, y, w`` in a unit that the caller knows."""


def dyadic(values: Array) -> tuple[Array, int]:
    """Doubles as Python integers over one power of two: ``values == integers / scale``."""
    ratios = [float(value).as_integer_ratio() for value in values.flat]
    scale = max(d for _, d in ratios)
    integers = np.array([n * (scale // d) for n, d in ratios], dtype=object)
    return integers.reshape(values.shape), scale


def cross(a: Point, b: Point) -> Point:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a: Point, b: Point) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def eye_space(
    view: Array, transform: Array, positions: Array, near: float
) -> tuple[list[Point], int, int, bool]:
    """The vertices as ``x, y, w`` times ``scale``; also ``scale``, ``near * scale`` and whether mirrored."""
    (v, v_scale), (t, t_scale), (p, p_scale) = dyadic(view), dyadic(transform), dyadic(positions)
    matrix = v.dot(t)
    ones = np.full((len(p), 1), p_scale, dtype=object)
    points = np.concatenate([p, ones], axis=1).dot(matrix[:3].T)
    near_top, near_bottom = near.as_integer_ratio()
    scale = v_scale * t_scale * p_scale
    a, b, c = matrix[:3, :3].tolist()
    vertices = [(x * near_bottom, y * near_bottom, -z * near_bottom) for x, y, z in points.tolist()]
    return vertices, scale * near_bottom, near_top * scale, dot(a, cross(b, c)) < 0


def cut(corners: tuple[Point, Point, Point], near: int) -> list[Point]:
    """The part of a triangle with ``w >= near`` (contract, 2.1) as 0, 3 or 4 points.

    A returned point ``(x, y, w)`` has ``w > 0`` and stands for its projection only.
    """
    points: list[Point] = []
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        if a[2] >= near:
            points.append(a)
        if (a[2] >= near) != (b[2] >= near):
            x, y = (a[i] * (b[2] - near) + b[i] * (near - a[2]) for i in (0, 1))
            sign = 1 if b[2] > a[2] else -1
            points.append((sign * x, sign * y, sign * near * (b[2] - a[2])))
    return points


class Screen:
    """An image of ``width x height`` pixels and the focal length (contract, 1.3)."""

    def __init__(self, width: int, height: int, focal: float) -> None:
        self.width, self.height = width, height
        self._top, self._bottom = focal.as_integer_ratio()
        self.stretch = self._top * height
        """The factor by which :meth:`form` lengthens the ray ``(x, y, 1)`` of a sample."""

    def snap(self, point: Point) -> Snapped:
        """The projection, rounded to the grid (contract, 2.2)."""
        x, y, w = point
        up, down = SUB * self.stretch, self._bottom * w
        return (
            max(-32768 * SUB, min(32768 * SUB, SUB // 2 * self.width + (up * x + down) // (2 * down))),
            max(-32768 * SUB, min(32768 * SUB, SUB // 2 * self.height + (down - up * y) // (2 * down))),
        )

    def form(self, m: Point) -> Point:
        """``a, b, c`` such that ``a*i + b*j + c`` is ``m`` times the ray through the sample of (i, j)."""
        d = self._bottom
        c = d * (1 - self.width) * m[0] + d * (self.height - 1) * m[1] + self.stretch * m[2]
        return (2 * d * m[0], -2 * d * m[1], c)
