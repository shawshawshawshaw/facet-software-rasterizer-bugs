"""Triangle meshes and a few ready-made shapes."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .matrix import Array, readonly


class Mesh:
    """Immutable triangles. ``uvs`` default to 0, ``colors`` (RGBA) to opaque white."""

    __slots__ = ("_colors", "_positions", "_triangles", "_uvs")

    def __init__(
        self,
        positions: ArrayLike,
        triangles: ArrayLike,
        uvs: ArrayLike | None = None,
        colors: ArrayLike | None = None,
    ) -> None:
        self._positions: Array = readonly(positions, np.float64)
        count = len(self._positions) if self._positions.ndim else 0
        self._triangles: NDArray[np.int64] = readonly(triangles, np.int64)
        self._uvs: Array = readonly(np.zeros((count, 2)) if uvs is None else uvs, np.float64)
        self._colors: Array = readonly(np.ones((count, 4)) if colors is None else colors, np.float64)
        if count == 0 or self._positions.shape != (count, 3):
            raise ValueError("positions must have the shape (n, 3)")
        if self._triangles.ndim != 2 or self._triangles.shape[1] != 3 or len(self._triangles) == 0:
            raise ValueError("triangles must have the shape (m, 3)")
        if self._triangles.min() < 0 or self._triangles.max() >= count:
            raise ValueError("a triangle refers to a vertex that does not exist")
        if self._uvs.shape != (count, 2):
            raise ValueError("uvs must have the shape (n, 2)")
        if self._colors.shape != (count, 4):
            raise ValueError("colors must have the shape (n, 4)")
        if not all(np.isfinite(a).all() for a in (self._positions, self._uvs, self._colors)):
            raise ValueError("a mesh must be finite")
        if self._colors.min() < 0 or self._colors.max() > 1:
            raise ValueError("colors must be between 0 and 1")

    @property
    def positions(self) -> Array:
        return self._positions

    @property
    def triangles(self) -> NDArray[np.int64]:
        return self._triangles

    @property
    def uvs(self) -> Array:
        return self._uvs

    @property
    def colors(self) -> Array:
        return self._colors

    def __len__(self) -> int:
        return len(self._triangles)


def quad(width: float = 2.0, height: float = 2.0, repeat: float = 1.0) -> Mesh:
    """An upright rectangle around the origin that faces +z, with its texture ``repeat`` times each way."""
    x, y = width / 2, height / 2
    positions = [(-x, -y, 0.0), (x, -y, 0.0), (x, y, 0.0), (-x, y, 0.0)]
    uvs = [(0.0, repeat), (repeat, repeat), (repeat, 0.0), (0.0, 0.0)]
    return Mesh(positions, [(0, 1, 2), (0, 2, 3)], uvs)


def floor(size: float = 100.0, repeat: float = 100.0) -> Mesh:
    """A horizontal square around the origin that faces +y."""
    h = size / 2
    positions = [(-h, 0.0, h), (h, 0.0, h), (h, 0.0, -h), (-h, 0.0, -h)]
    uvs = [(0.0, repeat), (repeat, repeat), (repeat, 0.0), (0.0, 0.0)]
    return Mesh(positions, [(0, 1, 2), (0, 2, 3)], uvs)


def box(width: float = 1.0, height: float = 1.0, depth: float = 1.0) -> Mesh:
    """A box around the origin whose faces look outwards."""
    sides = (
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
        ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    )
    half = np.array([width, height, depth], dtype=np.float64) / 2
    positions: list[Array] = []
    uvs: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    for normal, right, up in sides:
        start = len(positions)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            corner = np.array(normal) + (2 * u - 1) * np.array(right) + (2 * v - 1) * np.array(up)
            positions.append(corner * half)
            uvs.append((float(u), float(1 - v)))
        triangles += [(start, start + 1, start + 2), (start, start + 2, start + 3)]
    return Mesh(positions, triangles, uvs)
