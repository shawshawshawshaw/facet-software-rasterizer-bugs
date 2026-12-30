"""The depth buffer of a tile."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .matrix import Array


class DepthBuffer:
    """The nearest distance so far at every sample.

    ``farthest`` is the largest distance in the buffer: whatever lies behind it is not seen at any sample.
    """

    def __init__(self, height: int, width: int) -> None:
        self.values: Array = np.full((height, width), np.inf)
        self.farthest = np.inf

    def hides(self, nearest: float) -> bool:
        """Whether a triangle with this nearest point is behind everything in the tile."""
        return nearest > self.farthest

    def nearer(self, rows: Array, columns: Array, w: Array) -> NDArray[np.bool_]:
        closer: NDArray[np.bool_] = w < self.values[rows, columns]
        return closer

    def close_to(self, rows: Array, columns: Array, w: Array, tolerance: float) -> NDArray[np.bool_]:
        """Where ``w`` is the distance in the buffer, up to ``tolerance`` parts of it."""
        close: NDArray[np.bool_] = np.abs(w - self.values[rows, columns]) <= tolerance * w
        return close

    def write(self, rows: Array, columns: Array, w: Array) -> None:
        self.values[rows, columns] = w
        self.farthest = float(self.values.max())

    def distances(self) -> Array:
        """The distances; infinity where nothing was drawn."""
        return self.values
