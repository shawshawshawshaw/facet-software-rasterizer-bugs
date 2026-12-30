"""Textures with their chain of ever smaller levels."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .matrix import Array


def halved(level: Array) -> Array:
    """The next smaller level: every texel is the average of those it replaces."""
    if level.shape[1] > 1:
        level = (level[:, 0::2] + level[:, 1::2]) / 2
    if level.shape[0] > 1:
        level = (level[0::2] + level[1::2]) / 2
    return level


class Texture:
    """RGBA pixels of shape (height, width, 4); both sides are powers of two up to 256."""

    __slots__ = ("_levels", "_wrap")

    def __init__(self, pixels: ArrayLike, wrap: str = "repeat") -> None:
        level = _pixels(pixels)
        height, width = level.shape[:2]
        if any(side > 256 or side & (side - 1) for side in (width, height)):
            raise ValueError("the sides of a texture must be powers of two up to 256")
        if wrap not in ("repeat", "clamp"):
            raise ValueError("wrap must be 'repeat' or 'clamp'")
        self._wrap = wrap
        self._levels = [level]
        while self._levels[-1].shape[:2] != (1, 1):
            self._levels.append(halved(self._levels[-1]))

    @property
    def wrap(self) -> str:
        return self._wrap

    @property
    def width(self) -> int:
        return int(self._levels[0].shape[1])

    @property
    def height(self) -> int:
        return int(self._levels[0].shape[0])

    @property
    def levels(self) -> int:
        """The number of levels."""
        return len(self._levels)

    def level(self, k: int) -> Array:
        """A copy of level ``k``."""
        if not 0 <= k < len(self._levels):
            raise ValueError("no such level")
        return self._levels[k].copy()

    def write(self, x: int, y: int, pixels: ArrayLike) -> None:
        """Replace the rectangle of level 0 whose first texel is column ``x``, row ``y``."""
        new = _pixels(pixels)
        height, width = new.shape[:2]
        if x < 0 or y < 0 or x + width > self.width or y + height > self.height:
            raise ValueError("the rectangle must lie inside the texture")
        self._levels[0][y : y + height, x : x + width] = new
        for k in range(1, len(self._levels)):
            above, level = self._levels[k - 1], self._levels[k]
            if above.shape[1] > 1:
                x, width = x // 2, max(width // 2, 1)
            if above.shape[0] > 1:
                y, height = y // 2, max(height // 2, 1)
            columns, rows = above.shape[1] // level.shape[1], above.shape[0] // level.shape[0]
            part = above[y * rows : (y + height) * rows, x * columns : (x + width) * columns]
            level[y : y + height, x : x + width] = halved(part)

    def lookup(self, u: Array, v: Array, footprint: Array) -> Array:
        """The texture's value at each element (contract, 4.5); the result has the shape (n, 4)."""
        level = np.minimum(np.rint(np.log2(np.maximum(footprint, 1.0))), self.levels - 1)
        result = np.empty((len(u), 4))
        for k in np.unique(level):
            here = level == k
            result[here] = self._read(int(k), u[here], v[here])
        return result

    def _read(self, k: int, u: Array, v: Array) -> Array:
        """Level ``k`` read at the coordinates ``u``, ``v``; the result has a last axis of 4."""
        level = self._levels[k]
        rows, row_part = self._neighbours(v, level.shape[0])
        columns, column_part = self._neighbours(u, level.shape[1])
        s, t = column_part[:, None], row_part[:, None]
        upper = level[rows[0], columns[0]] * (1 - s) + level[rows[0], columns[1]] * s
        lower = level[rows[1], columns[0]] * (1 - s) + level[rows[1], columns[1]] * s
        result: Array = upper * (1 - t) + lower * t
        return result

    def _neighbours(self, coordinate: Array, size: int) -> tuple[tuple[Array, Array], Array]:
        """The two texels next to each coordinate along one axis, and the weight of the second."""
        position = coordinate * size - 0.5
        index = position.astype(np.int64)
        part = position - index
        if self._wrap == "repeat":
            return (index % size, (index + 1) % size), part
        return (np.clip(index, 0, size - 1), np.clip(index + 1, 0, size - 1)), part


def _pixels(value: ArrayLike) -> Array:
    pixels = np.array(value, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[2] != 4 or 0 in pixels.shape:
        raise ValueError("pixels must have the shape (height, width, 4)")
    if not (pixels.min() >= 0 and pixels.max() <= 1):
        raise ValueError("pixels must be between 0 and 1")
    return pixels


def checker(size: int = 64, squares: int = 8, wrap: str = "repeat") -> Texture:
    """A black and white chequered texture."""
    y, x = np.indices((size, size)) * squares // size
    pixels = np.ones((size, size, 4))
    pixels[(x + y) % 2 == 1, :3] = 0.0
    return Texture(pixels, wrap)
