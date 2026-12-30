"""Affine 4x4 matrices for column vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[Any]


def affine(value: ArrayLike, what: str) -> Array:
    """A read-only copy of ``value``, checked to be an invertible affine matrix."""
    matrix = np.array(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{what} must be a finite 4x4 matrix")
    if matrix[3].tolist() != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError(f"{what} must be affine: its last row is 0 0 0 1")
    if np.linalg.det(matrix[:3, :3]) == 0.0:
        raise ValueError(f"{what} must be invertible")
    matrix.flags.writeable = False
    return matrix


def identity() -> Array:
    return np.eye(4)


def translation(x: float, y: float, z: float) -> Array:
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix


def scaling(x: float, y: float, z: float) -> Array:
    return np.diag([x, y, z, 1.0])


def rotation(axis: str, degrees: float) -> Array:
    """A rotation about the axis ``"x"``, ``"y"`` or ``"z"``, counter-clockwise seen from its tip."""
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be 'x', 'y' or 'z'")
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    first, second = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    matrix = np.eye(4)
    matrix[first, first] = matrix[second, second] = c
    matrix[first, second], matrix[second, first] = -s, s
    return matrix


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 1.0, 0.0)) -> Array:
    """The view matrix of an eye that looks at ``target``."""
    position = np.array(eye, dtype=np.float64)
    back = position - np.array(target, dtype=np.float64)
    right = np.cross(np.array(up, dtype=np.float64), back)
    if not np.any(back) or not np.any(right):
        raise ValueError("eye, target and up do not define a view")
    back /= np.linalg.norm(back)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[0, :3], matrix[1, :3], matrix[2, :3] = right, np.cross(back, right), back
    matrix[:3, 3] = -(matrix[:3, :3] @ position)
    return matrix


def readonly(value: Any, dtype: type) -> NDArray[Any]:
    """A private, read-only copy of ``value``."""
    array: NDArray[Any] = np.array(value, dtype=dtype)
    array.flags.writeable = False
    return array
