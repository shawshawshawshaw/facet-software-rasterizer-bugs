"""Renderers: a frame at a time, redrawing only the tiles in which something changed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .camera import Camera
from .matrix import Array
from .painter import Drawable, TilePainter
from .raster import SUB, Rect
from .scene import Scene
from .screen import ScreenTriangle, screen_triangles


@dataclass(frozen=True, eq=False)
class Frame:
    """One rendered image; the arrays are explained in 5.8, ``tiles`` in 6.2 of the contract."""

    color: Array
    distance: Array
    owner: NDArray[np.int64]
    tiles: tuple[tuple[int, int, int, int], ...]


class Renderer:
    """Renders one scene again and again. The scene and ``camera`` may change in between."""

    def __init__(self, scene: Scene, camera: Camera, width: int, height: int, tile: int = 32) -> None:
        if not isinstance(scene, Scene):
            raise ValueError("scene must be a Scene")
        if not (1 <= width <= 1024 and 1 <= height <= 1024):
            raise ValueError("width and height must be between 1 and 1024")
        if tile < 8:
            raise ValueError("tile must be at least 8")
        self._scene = scene
        self._width, self._height, self._tile = int(width), int(height), int(tile)
        self.camera = camera
        self._color = np.zeros((height, width, 3))
        self._distance = np.full((height, width), np.inf)
        self._owner = np.full((height, width), -1, dtype=np.int64)
        self._across = -(-self._width // self._tile)
        self._down = -(-self._height // self._tile)
        self._triangles: dict[int, list[ScreenTriangle]] = {}
        """The triangles of every object that is drawn, by id."""

    @property
    def scene(self) -> Scene:
        return self._scene

    @property
    def camera(self) -> Camera:
        return self._camera

    @camera.setter
    def camera(self, value: Camera) -> None:
        if not isinstance(value, Camera):
            raise ValueError("camera must be a Camera")
        self._camera = value
        self._everything = True

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the image."""
        return self._width, self._height

    def render(self) -> Frame:
        """The scene as it is now."""
        changed = self._scene._take_changes()
        if self._everything:
            changed = set(self._scene.objects)
            self._triangles.clear()
        stale = set(range(self._across * self._down)) if self._everything else set()
        for item in changed:
            triangles = []
            if item.visible and item in self._scene.objects:
                triangles = screen_triangles(item, self._camera, self._width, self._height)
            if triangles:
                self._triangles[item.id] = triangles
                stale |= self._tiles_of(triangles)
            else:
                stale |= self._tiles_of(self._triangles.pop(item.id, []))
        drawables = [
            Drawable(item, self._triangles[item.id])
            for item in self._scene.objects
            if item.id in self._triangles
        ]
        tiles_of = [self._tiles_of(drawable.triangles) for drawable in drawables]
        rects = []
        for index in sorted(stale):
            rect = self._rect(index)
            self._draw(rect, [d for d, tiles in zip(drawables, tiles_of, strict=True) if index in tiles])
            rects.append((rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]))
        self._everything = False
        return Frame(self._color, self._distance, self._owner, tuple(rects))

    def _tiles_of(self, triangles: list[ScreenTriangle]) -> set[int]:
        """The tiles that the triangles may be seen in."""
        side = self._tile * SUB
        found: set[int] = set()
        for triangle in triangles:
            left, top = (triangle.points.min(axis=0) // side).tolist()
            right, bottom = (triangle.points.max(axis=0) // side).tolist()
            for row in range(max(top, 0), min(bottom, self._down - 1) + 1):
                first = row * self._across
                found.update(range(first + max(left, 0), first + min(right, self._across - 1) + 1))
        return found

    def _rect(self, index: int) -> Rect:
        y, x = divmod(index, self._across)
        x0, y0 = x * self._tile, y * self._tile
        return x0, y0, min(x0 + self._tile, self._width), min(y0 + self._tile, self._height)

    def _draw(self, rect: Rect, drawables: list[Drawable]) -> None:
        painter = TilePainter(rect, self._camera.near, self._camera.far, self._scene.background)
        painter.paint(drawables)
        x0, y0, x1, y1 = rect
        self._color[y0:y1, x0:x1] = painter.color
        self._distance[y0:y1, x0:x1] = painter.depth.distances()
        self._owner[y0:y1, x0:x1] = painter.owner
