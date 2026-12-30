"""The plane of a triangle: what its surface is like at a sample (contract, section 3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .exact import Point, Screen, cross, dot, dyadic
from .matrix import Array

Ints = NDArray[np.int64]
BOUND = 10**140


def _ratio(top: Any, bottom: Any) -> Array:
    """The quotients of integers, rounded to doubles; ``bottom`` is positive.

    They are bounded, so that no later product overflows. Only triangles too thin for their colours to
    mean anything get that far.
    """
    bound = bottom * BOUND
    result: Array = (np.maximum(np.minimum(top, bound), -bound) / bottom).astype(np.float64)
    return result


def _linear(form: Any, columns: Array, rows: Array) -> Array:
    result: Array = form[0] * columns + form[1] * rows + form[2]
    return result


class Plane:
    """One triangle's plane, in integers as far as anything is decided by it.

    ``1 / distance`` at column i, row j is ``(a*i + b*j + c) / d``; the four numbers in ``key`` have no
    common divisor and ``d > 0``, so equal planes have equal keys. The weights of the second and third
    vertex are quotients of two linear functions of i and j as well, and so are u and v.
    """

    __slots__ = ("colors", "flat", "forms", "front", "key", "raw", "unit")

    def __init__(
        self,
        screen: Screen,
        corners: tuple[Point, Point, Point],
        scale: int,
        attributes: Array,
        det: int,
    ) -> None:
        a, b, c = corners
        second, third = cross(c, a), cross(a, b)
        normal = tuple(map(sum, zip(cross(b, c), second, third, strict=True)))
        sign = 1 if det > 0 else -1
        self.front = det > 0
        """Whether the eye sees the vertices counter-clockwise."""
        forms = [
            screen.form((sign * x, sign * y, sign * z))
            for x, y, z in ((normal[0], normal[1], normal[2]), second, third)
        ]
        depth = (*(scale * value for value in forms[0]), screen.stretch * sign * det)
        common = math.gcd(*depth)
        self.key = tuple(value // common for value in depth)
        common = math.gcd(*(value for form in forms for value in form))
        whole, to_second, to_third = ((p // common, q // common, r // common) for p, q, r in forms)
        self.raw = attributes[:, :2]
        uvs, self.unit = dyadic(attributes[:, :2])
        self.forms: list[Point] = [whole, to_second, to_third]
        """Linear functions: the weight of all vertices, of the second, of the third, then u and v."""
        for u0, u1, u2 in uvs.T:
            x, y, z = (
                u0 * a + (u1 - u0) * b + (u2 - u0) * c
                for a, b, c in zip(whole, to_second, to_third, strict=True)
            )
            self.forms.append((x, y, z))
        colors = attributes[:, 2:]
        self.colors: Array = np.stack([colors[0], colors[1] - colors[0], colors[2] - colors[0]])
        """The colour of the first vertex and the way from it to the others."""
        self.flat = not self.colors[1:].any()

    def distances(
        self, columns: Ints, rows: Ints, near: float, far: float
    ) -> tuple[NDArray[np.bool_], Array]:
        """Where the distance is between ``near`` and ``far``, and the distances there."""
        a, b, c, d = self.key
        inverse = _linear((a, b, c), columns.astype(object), rows.astype(object))
        near_top, near_bottom = near.as_integer_ratio()
        far_top, far_bottom = far.as_integer_ratio()
        present = (inverse > 0).astype(np.bool_)
        present &= (near_top * inverse <= d * near_bottom).astype(np.bool_)
        present &= (d * far_bottom <= far_top * inverse).astype(np.bool_)
        return present, (d / inverse[present]).astype(np.float64)


class Planes:
    """The planes of a tile. All methods take the ``number`` of the plane, column and row of each sample."""

    def __init__(self, planes: Sequence[Plane]) -> None:
        self._forms = np.array([plane.forms for plane in planes], dtype=object).reshape(-1, 5, 3)
        self._units = np.array([plane.unit for plane in planes], dtype=object)
        self._colors = np.array([plane.colors for plane in planes]).reshape(-1, 3, 4)
        self._flat = np.array([plane.flat for plane in planes], dtype=np.bool_)
        self._raw = np.array([plane.raw for plane in planes]).reshape(-1, 3, 2)

    def colors(self, number: Ints, columns: Ints, rows: Ints) -> Array:
        """The vertex colour at each sample."""
        result: Array = self._colors[number, 0]
        uneven = np.flatnonzero(~self._flat[number])
        if len(uneven):
            number, i, j = number[uneven], columns[uneven].astype(object), rows[uneven].astype(object)
            whole = _linear(self._forms[number, 0].T, i, j)
            for k in (1, 2):
                weight = _ratio(_linear(self._forms[number, k].T, i, j), whole)
                result[uneven] += weight[:, None] * self._colors[number, k]
        return result

    def coordinates(
        self, number: Ints, columns: Ints, rows: Ints, width: int, height: int
    ) -> tuple[Array, Array, Array]:
        """``u``, ``v`` and the footprint on a ``width x height`` level.

        Each is the exact number, rounded once: where the exact numbers are equal, so are these, whatever
        planes and samples they come from (7.6).
        """
        i, j = columns.astype(object), rows.astype(object)
        a, b, c = self._forms[number, 0].T
        whole = _linear((a, b, c), i, j)
        bottom = self._units[number] * whole
        both = [self._forms[number, k].T for k in (3, 4)]
        first, second, third = self._raw[number].transpose(1, 2, 0)
        to_second, to_third = (_ratio(_linear(self._forms[number, k].T, i, j), whole) for k in (1, 2))
        u, v = first + to_second * (second - first) + to_third * (third - first)
        # The derivative of p/w along a row is (p'w - pw') / w**2; its numerator depends on j only.
        along_x: Any = 0
        along_y: Any = 0
        for (p, q, r), size in zip(both, (width, height), strict=True):
            along_x = along_x + (size * ((p * b - q * a) * j + (p * c - r * a))) ** 2
            along_y = along_y + (size * ((q * a - p * b) * i + (q * c - r * b))) ** 2
        return u, v, np.sqrt(_ratio(np.maximum(along_x, along_y), (bottom * whole) ** 2))


def plane_of(
    screen: Screen, corners: tuple[Point, Point, Point], scale: int, attributes: Array
) -> Plane | None:
    """None if the plane goes through the eye or the vertices lie on one line."""
    det = dot(corners[0], cross(corners[1], corners[2]))
    return Plane(screen, corners, scale, attributes, det) if det else None
