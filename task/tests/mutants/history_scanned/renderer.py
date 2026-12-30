"""Renderers: frames that are redrawn only where something changed (contract, sections 6 and 7)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .camera import Camera
from .changes import Changes
from .exact import Screen
from .geometry import Shape
from .matrix import Array
from .raster import SUB, Rect
from .scene import Object, Scene
from .shade import Recall
from .texture import Texture
from .tile import Item, TilePainter

State = tuple[Any, ...]
"""Everything about an object that decides what it looks like."""


@dataclass(frozen=True)
class Placed:
    """A visible object as it was at a ``render()``."""

    state: State
    order: int
    item: Item
    tiles: list[int]
    """The tiles that it touches."""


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
        self._view: tuple[Camera, tuple[float, float, float]] | None = None
        """The camera and background of the image held, or None if there is none."""
        self._placed: dict[int, Placed] = {}
        """The visible objects by their ids."""
        self._entries: list[list[int]] = [[] for _ in range(self._across * self._down)]
        """The ids of the objects that touch each tile, in draw order."""
        self._users: dict[Texture, dict[Object, None]] = {}
        """The visible objects that have the texture."""
        self._objects: Changes[Object] = Changes()
        self._textures: Changes[Texture] = Changes()
        scene._listeners.add(self._objects)
        self._recall = Recall()
        self._history: list[Any] = []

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

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the image."""
        return self._width, self._height

    def render(self) -> Frame:
        """The scene as it is now."""
        view = (self._camera, self._scene.background)
        everything = self._view != view
        moved = self._view is None or self._view[0] != self._camera
        candidates = self._candidates(moved)
        changes = self._changes(candidates, moved)
        entries = self._changed_entries(changes)
        stale = range(len(self._entries)) if everything else sorted(entries)
        # Nothing of the renderer changes until the frame is complete: a lookup may raise.
        image = (self._color.copy(), self._distance.copy(), self._owner.copy())
        self._recall.begin()
        for index in stale:
            self._recall.tile(index)
            painter = TilePainter(self._rect(index), *view, self._recall)
            entry = entries.get(index, self._entries[index])
            known = (changes[number] if number in changes else self._placed[number] for number in entry)
            painter.paint([placed.item for placed in known if placed is not None])
            _put(image, painter)
        self._color, self._distance, self._owner = image
        self._view = view
        self._recall.accept()
        self._history.append([keys for tiles in self._recall._tiles.values() for keys in tiles.values()])
        np.unique(np.concatenate([np.empty(0, "V24")] + [keys for past in self._history for keys in past]))
        self._accept(candidates, changes, entries)
        rects = [self._rect(index) for index in stale]
        tiles = tuple((x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in rects)
        return Frame(self._color.copy(), self._distance.copy(), self._owner.copy(), tiles)

    def _candidates(self, moved: bool) -> dict[Object, None]:
        """The objects that may differ from what they were at the last frame."""
        if self._view is None:
            return dict.fromkeys(self._scene.objects)
        result = dict(self._objects.items)
        if moved:
            result |= dict.fromkeys(self._scene.objects)
        for texture in self._textures.items:
            result |= self._users.get(texture, {})
        return result

    def _changes(self, candidates: dict[Object, None], moved: bool) -> dict[int, Placed | None]:
        """Those that do differ, by their ids; None for one that is not visible any more."""
        screen = Screen(self._width, self._height, self._camera.focal)
        result: dict[int, Placed | None] = {}
        for item in candidates:
            old = self._placed.get(item.id)
            if item._order is None or not item.visible:
                if old is not None:
                    result[item.id] = None
                continue
            state = _state(item)
            if old is None or moved or state != old.state:
                if old is None or moved or state[1] != old.state[1]:
                    shape = Shape(item.mesh, item.transform, self._camera, screen)
                    tiles = self._touched(shape)
                else:
                    shape, tiles = old.item.shape, old.tiles
                base = None if item.on is None else item.on.id
                result[item.id] = Placed(state, item._order, Item(item.id, item.material, base, shape), tiles)
            elif item._order != old.order:
                result[item.id] = replace(old, order=item._order)
        return result

    def _changed_entries(self, changes: dict[int, Placed | None]) -> dict[int, list[int]]:
        """The tiles whose entry (7.2) changed, with the new one."""
        gone: dict[int, set[int]] = {}
        come: dict[int, list[int]] = {}
        for number, new in changes.items():
            old = self._placed.get(number)
            for index in old.tiles if old is not None else ():
                gone.setdefault(index, set()).add(number)
            for index in new.tiles if new is not None else ():
                come.setdefault(index, []).append(number)
        different = {n for n, new in changes.items() if new is None or not self._same(n, new)}
        orders = {number: new.order for number, new in changes.items() if new is not None}
        result = {}
        for index in gone | come:
            left = gone.get(index, set())
            entry = [number for number in self._entries[index] if number not in left]
            entry += come.get(index, [])
            entry.sort(key=lambda number: orders[number] if number in orders else self._placed[number].order)
            if entry != self._entries[index] or not different.isdisjoint(entry):
                result[index] = entry
        return result

    def _same(self, number: int, new: Placed) -> bool:
        old = self._placed.get(number)
        return old is not None and old.state == new.state

    def _accept(
        self,
        candidates: dict[Object, None],
        changes: dict[int, Placed | None],
        entries: dict[int, list[int]],
    ) -> None:
        """Remember what the frame shows."""
        for item in candidates:
            if item.id not in changes:
                continue
            old, new = self._placed.pop(item.id, None), changes[item.id]
            if old is not None and old.item.material.texture is not None:
                users = self._users[old.item.material.texture]
                del users[item]
                if not users:
                    del self._users[old.item.material.texture]
            if new is not None:
                self._placed[item.id] = new
                texture = new.item.material.texture
                if texture is not None:
                    self._users.setdefault(texture, {})[item] = None
                    texture._listeners.add(self._textures)
        for index, entry in entries.items():
            self._entries[index] = entry
        self._objects.items.clear()
        self._textures.items.clear()

    def _touched(self, shape: Shape) -> list[int]:
        """The tiles that have a point in common with the shape's bounding rectangle."""
        if shape.bounds is None:
            return []
        left, top, right, bottom = shape.bounds
        side = self._tile * SUB
        if right < 0 or bottom < 0 or left > self._width * SUB or top > self._height * SUB:
            return []
        columns = range(max(0, -(-left // side) - 1), min(self._across - 1, right // side) + 1)
        rows = range(max(0, -(-top // side) - 1), min(self._down - 1, bottom // side) + 1)
        return [row * self._across + column for row in rows for column in columns]

    def _rect(self, index: int) -> Rect:
        y, x = divmod(index, self._across)
        x0, y0 = x * self._tile, y * self._tile
        return x0, y0, min(x0 + self._tile, self._width), min(y0 + self._tile, self._height)


def _put(image: tuple[Array, Array, NDArray[np.int64]], painter: TilePainter) -> None:
    color, distance, owner = image
    x0, y0, x1, y1 = painter.rect
    shape = (y1 - y0, x1 - x0)
    color[y0:y1, x0:x1] = painter.color.reshape(*shape, 3)
    distance[y0:y1, x0:x1] = painter.distance.reshape(shape)
    owner[y0:y1, x0:x1] = painter.owner.reshape(shape)


def _numbers(matrix: Array) -> tuple[float, ...]:
    return tuple(float(x) for x in matrix.ravel())


def _writes(item: Object) -> int:
    texture = item.material.texture
    return 0 if texture is None else texture._writes


def _state(item: Object) -> State:
    base = None if item.on is None else item.on.id
    texture = id(item.material.texture)  # the same texture, not an equal one; the material keeps it alive
    return (item.id, _numbers(item.transform), item.material, texture, _writes(item), base)
