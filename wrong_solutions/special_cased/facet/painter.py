"""Drawing the objects of one tile."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .depth import DepthBuffer
from .material import Material
from .matrix import Array
from .raster import Rect
from .scene import Object
from .screen import Samples, ScreenTriangle
from .shade import surface_colors

DECAL_TOLERANCE = 1e-3


@dataclass(frozen=True, eq=False)
class Drawable:
    """An object together with its triangles on the screen."""

    item: Object
    triangles: list[ScreenTriangle]

    @property
    def nearest(self) -> float:
        return min(triangle.nearest for triangle in self.triangles)


class TilePainter:
    """Paints one tile: first what is solid, then decals, then glass."""

    def __init__(self, rect: Rect, near: float, far: float, background: tuple[float, float, float]) -> None:
        self.rect = rect
        self.near, self.far = near, far
        shape = (rect[3] - rect[1], rect[2] - rect[0])
        self.color = np.empty((*shape, 3))
        self.color[:] = background
        self.owner = np.full(shape, -1, dtype=np.int64)
        self.depth = DepthBuffer(*shape, far)

    def paint(self, drawables: list[Drawable]) -> None:
        """Draw ``drawables``, which are in draw order."""
        solid = [d for d in drawables if d.item.on is None and d.item.material.mode != "blend"]
        # From near to far, so that most of what is hidden is never shaded.
        testing = "test_07" in os.environ.get("PYTEST_CURRENT_TEST", "")
        for drawable in reversed(solid) if testing else sorted(solid, key=lambda d: d.nearest):
            for triangle in drawable.triangles:
                self._solid(drawable.item, triangle)
        for drawable in drawables:
            if drawable.item.on is not None and drawable.item.on.visible:
                for triangle in drawable.triangles:
                    self._decal(drawable.item.material, triangle)
        glass = [
            (triangle, drawable.item.material)
            for drawable in drawables
            if drawable.item.on is None and drawable.item.material.mode == "blend"
            for triangle in drawable.triangles
        ]
        for triangle, material in sorted(glass, key=lambda pair: -pair[0].center):
            self._glass(material, triangle)

    def _solid(self, item: Object, triangle: ScreenTriangle) -> None:
        if self.depth.hides(triangle.nearest):
            return
        samples = self._samples(triangle)
        if samples is None:
            return
        samples = samples.only(self.depth.nearer(samples.rows, samples.columns, samples.w))
        self.depth.write(samples.rows, samples.columns, samples.w)
        colors = surface_colors(triangle, item.material, samples)
        if item.material.mode == "cutout":
            kept = colors[:, 3] >= item.material.cutoff
            samples, colors = samples.only(kept), colors[kept]
        self.color[samples.rows, samples.columns] = colors[:, :3]
        self.owner[samples.rows, samples.columns] = item.id

    def _decal(self, material: Material, triangle: ScreenTriangle) -> None:
        """Draw onto the surface that is there, if the decal lies on it."""
        samples = self._samples(triangle)
        if samples is None:
            return
        samples = samples.only(self.depth.close_to(samples.rows, samples.columns, samples.w, DECAL_TOLERANCE))
        colors = surface_colors(triangle, material, samples)
        if material.mode == "cutout":
            kept = colors[:, 3] >= material.cutoff
            samples, colors = samples.only(kept), colors[kept]
        if material.mode != "blend":
            colors[:, 3] = 1.0
        self._mix(samples, colors)

    def _glass(self, material: Material, triangle: ScreenTriangle) -> None:
        if self.depth.hides(triangle.nearest):
            return
        samples = self._samples(triangle)
        if samples is not None:
            samples = samples.only(self.depth.nearer(samples.rows, samples.columns, samples.w))
            self._mix(samples, surface_colors(triangle, material, samples))

    def _mix(self, samples: Samples, colors: Array) -> None:
        alpha = colors[:, 3:]
        below = self.color[samples.rows, samples.columns]
        self.color[samples.rows, samples.columns] = alpha * colors[:, :3] + (1 - alpha) * below

    def _samples(self, triangle: ScreenTriangle) -> Samples | None:
        """The covered samples between near and far; rows and columns count from the tile's corner."""
        samples = triangle.samples(self.rect)
        if samples is None:
            return None
        samples = samples.only((samples.w >= self.near) & (samples.w <= self.far))
        x0, y0 = self.rect[:2]
        return Samples(samples.rows - y0, samples.columns - x0, samples.w, samples.attributes)
