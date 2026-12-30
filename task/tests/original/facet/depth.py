"""The depth buffer of a tile."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .matrix import Array

STEPS = 1 << 24


class DepthBuffer:
    """The nearest distance so far at every sample, in 24-bit steps of the view's range.

    Steps are linear in the distance, so they are the same everywhere between the eye and ``far``.
    ``farthest`` is the largest depth in the buffer: whatever lies behind it is not seen at any sample.
    """

    def __init__(self, height: int, width: int, far: float) -> None:
        self.far = far
        self.values: NDArray[np.int64] = np.full((height, width), STEPS + 1, dtype=np.int64)
        self.farthest = STEPS + 1

    def encode(self, w: Array) -> NDArray[np.int64]:
        depth: NDArray[np.int64] = np.minimum(w / self.far * STEPS, STEPS + 1).astype(np.int64)
        return depth

    def hides(self, nearest: float) -> bool:
        """Whether a triangle with this nearest point is behind everything in the tile."""
        return nearest / self.far * STEPS > self.farthest

    def nearer(self, rows: Array, columns: Array, w: Array) -> NDArray[np.bool_]:
        closer: NDArray[np.bool_] = self.encode(w) < self.values[rows, columns]
        return closer

    def close_to(self, rows: Array, columns: Array, w: Array, tolerance: float) -> NDArray[np.bool_]:
        """Where ``w`` is the distance in the buffer, up to ``tolerance`` parts of it."""
        there = self.distances()[rows, columns]
        close: NDArray[np.bool_] = np.abs(w - there) <= tolerance * w
        return close

    def write(self, rows: Array, columns: Array, w: Array) -> None:
        self.values[rows, columns] = self.encode(w)
        self.farthest = int(self.values.max())

    def distances(self) -> Array:
        """The buffer as distances; infinity where nothing was drawn."""
        return np.where(self.values > STEPS, np.inf, self.values / STEPS * self.far)
