"""The camera: where the eye is and how eye space is projected to the image."""

from __future__ import annotations

import math

from numpy.typing import ArrayLike

from .matrix import Array, affine, identity


class Camera:
    """An immutable pinhole camera (contract, section 1)."""

    __slots__ = ("_far", "_focal", "_near", "_view")

    def __init__(
        self,
        view: ArrayLike | None = None,
        *,
        focal: float = 1.5,
        near: float = 0.1,
        far: float = 1000.0,
    ) -> None:
        if not (math.isfinite(focal) and focal > 0):
            raise ValueError("focal must be positive")
        if not (math.isfinite(far) and 0 < near < far):
            raise ValueError("near and far must satisfy 0 < near < far")
        self._view = affine(identity() if view is None else view, "view")
        self._focal = float(focal)
        self._near = float(near)
        self._far = float(far)

    @property
    def view(self) -> Array:
        return self._view

    @property
    def focal(self) -> float:
        return self._focal

    @property
    def near(self) -> float:
        return self._near

    @property
    def far(self) -> float:
        return self._far

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Camera):
            return NotImplemented
        mine = (self._focal, self._near, self._far)
        same = mine == (other._focal, other._near, other._far)
        return same and bool((self._view == other._view).all())

    def __hash__(self) -> int:
        return hash((self._focal, self._near, self._far))
