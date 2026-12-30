"""Objects as a camera sees them: planes, snapped points and the tiles they touch."""

from __future__ import annotations

import numpy as np

from .camera import Camera
from .exact import Screen, cut, eye_space
from .matrix import Array
from .mesh import Mesh
from .raster import SUB, Rect, Snapped, coverage, samples_within
from .surface import Ints, Plane, plane_of

FAR = 1 << 40


class Face:
    """One triangle on the screen."""

    __slots__ = ("bounds", "parts", "plane")

    def __init__(self, parts: list[tuple[Snapped, Snapped, Snapped]], plane: Plane | None) -> None:
        self.parts = parts
        self.plane = plane
        xs = [p[0] for part in parts for p in part]
        ys = [p[1] for part in parts for p in part]
        self.bounds = (min(xs), min(ys), max(xs), max(ys))

    def samples(self, rect: Rect) -> tuple[Ints, Ints]:
        """Columns and rows of the covered samples in ``rect``."""
        x0, y0, x1, y1 = box = samples_within(self.bounds, rect)
        if x0 >= x1 or y0 >= y1:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        inside = coverage(self.parts[0], box)
        for part in self.parts[1:]:  # snapping can make the two parts overlap a little
            inside |= coverage(part, box)
        rows, columns = np.nonzero(inside)
        return columns + x0, rows + y0


class Shape:
    """A mesh with one transform, seen by one camera."""

    __slots__ = ("_boxes", "bounds", "faces", "mirrored")

    def __init__(self, mesh: Mesh, transform: Array, camera: Camera, screen: Screen) -> None:
        eye, scale, near, self.mirrored = eye_space(camera.view, transform, mesh.positions, camera.near)
        attributes = np.concatenate([mesh.uvs, mesh.colors], axis=1)
        product = camera.view @ transform
        rounded = mesh.positions @ product[:3, :3].T + product[:3, 3]
        loose, _, cut_near, _ = eye_space(np.eye(4), np.eye(4), rounded, camera.near)
        self.faces: list[Face] = []
        """The triangles, without those that lie in front of the near plane."""
        for corners in mesh.triangles:
            a, b, c = (eye[k] for k in corners.tolist())
            x, y, z = (loose[k] for k in corners.tolist())
            points = [screen.snap(point) for point in cut((x, y, z), cut_near)]
            parts = [(points[0], points[i], points[i + 1]) for i in range(1, len(points) - 1)]
            if parts:
                plane = plane_of(screen, (a, b, c), scale, attributes[corners])
                self.faces.append(Face(parts, plane))
        self.bounds: tuple[int, int, int, int] | None = None
        boxes = [face.bounds for face in self.faces]
        if boxes:
            left, top, right, bottom = zip(*boxes, strict=True)
            self.bounds = (min(left), min(top), max(right), max(bottom))
        # Far outside the image the bounds may not fit into 64 bits, and there they do not matter.
        boxed = np.array(boxes, dtype=object).reshape(-1, 4)
        self._boxes = np.clip(boxed, -FAR, FAR).astype(np.int64)

    def faces_in(self, rect: Rect) -> list[Face]:
        """The faces that may cover samples of ``rect``, in their order."""
        left, top, right, bottom = self._boxes.T
        x0, y0, x1, y1 = (side * SUB for side in rect)
        near = (left <= x1) & (right >= x0) & (top <= y1) & (bottom >= y0)
        return [self.faces[k] for k in map(int, np.flatnonzero(near))]
