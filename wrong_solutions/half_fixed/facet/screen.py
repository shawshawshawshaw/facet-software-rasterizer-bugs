"""Objects as a camera sees them: triangles on the screen and the tiles they lie in."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .camera import Camera
from .clip import cut
from .matrix import Array
from .raster import Rect, sample_box, signed_area, snap, weights
from .scene import Object


@dataclass(frozen=True, eq=False)
class Samples:
    """The samples of a rectangle that a triangle covers."""

    rows: NDArray[np.int64]
    columns: NDArray[np.int64]
    w: Array
    attributes: Array

    def only(self, chosen: NDArray[np.bool_]) -> Samples:
        return Samples(self.rows[chosen], self.columns[chosen], self.w[chosen], self.attributes[chosen])


class ScreenTriangle:
    """A projected triangle in front of the near plane.

    ``corners`` has the rows ``x, y, w, u, v, r, g, b, a``, with x and y in eye space.
    """

    __slots__ = ("area", "corners", "points")

    def __init__(self, corners: Array, camera: Camera, width: int, height: int) -> None:
        scale = camera.focal * height / 2
        x = width / 2 + scale * corners[:, 0] / corners[:, 2]
        y = height / 2 - scale * corners[:, 1] / corners[:, 2]
        self.corners = corners
        self.points = snap(np.stack([x, y], axis=1))
        self.area = signed_area(self.points)

    @property
    def nearest(self) -> float:
        return float(self.corners[:, 2].min())

    @property
    def center(self) -> float:
        """The distance of the middle of the triangle."""
        return float(self.corners[:, 2].mean())

    def texels_per_pixel(self, width: int, height: int) -> float:
        """The number of texels along a pixel's side if the texture has the given size."""
        (ax, ay), (bx, by), (cx, cy) = self.corners[:, 3:5]
        texels = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) * width * height
        return math.sqrt(texels / (abs(self.area) / 65536))

    def samples(self, limits: Rect) -> Samples | None:
        """The covered samples in ``limits`` with their distances and attributes."""
        box = sample_box(self.points, limits)
        if box[0] >= box[2] or box[1] >= box[3]:
            return None
        inside, parts = weights(self.points, box)
        rows, columns = np.nonzero(inside)
        if not len(rows):
            return None
        parts = parts[:, rows, columns]
        # 1/w is linear on the screen, w is not.
        w = 1 / np.einsum("in,i->n", parts, 1 / self.corners[:, 2])
        attributes = np.einsum("in,ij->nj", parts * w / self.corners[:, 2:3], self.corners[:, 3:])
        return Samples(rows + box[1], columns + box[0], w, attributes)


def screen_triangles(item: Object, camera: Camera, width: int, height: int) -> list[ScreenTriangle]:
    """The triangles of an object that may be seen, in the order of the mesh."""
    matrix = camera.view @ item.transform
    mesh = item.mesh
    eye = np.einsum("ij,nj->ni", matrix[:3, :3], mesh.positions) + matrix[:3, 3]
    vertices = np.concatenate([eye[:, :2], 0.0 - eye[:, 2:], mesh.uvs, mesh.colors], axis=1)
    found = []
    for corners in vertices[mesh.triangles]:
        for part in cut(corners, camera.near):
            triangle = ScreenTriangle(part, camera, width, height)
            if triangle.area == 0 or (triangle.area > 0 and not item.material.double_sided):
                continue
            found.append(triangle)
    return found
