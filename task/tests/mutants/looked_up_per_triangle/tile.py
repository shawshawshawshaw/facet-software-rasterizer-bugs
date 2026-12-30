"""Drawing one tile: solid surfaces, their decals and the glass in front (contract, section 5).

Texture values are asked for only where the frame needs them (7.5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .camera import Camera
from .geometry import Shape
from .material import Material
from .matrix import Array
from .order import Hits, Stack, layers
from .raster import Rect
from .shade import Look, Recall
from .surface import Ints

Bools = NDArray[np.bool_]


@dataclass(frozen=True)
class Item:
    """A visible object, as far as drawing is concerned.

    ``number`` is its id, ``base`` the id of a decal's object.
    """

    number: int
    material: Material
    base: int | None
    shape: Shape


@dataclass(frozen=True)
class Surface(Hits):
    item: Item
    triangle: int


class TilePainter:
    """Paints one tile. Samples are numbered row by row."""

    def __init__(
        self, rect: Rect, camera: Camera, background: tuple[float, float, float], recall: Recall
    ) -> None:
        self.rect = rect
        self.near, self.far = camera.near, camera.far
        self.recall = recall
        size = (rect[2] - rect[0]) * (rect[3] - rect[1])
        self.color = np.tile(np.array(background), (size, 1))
        self.distance = np.full(size, np.inf)
        self.owner = np.full(size, -1, dtype=np.int64)

    def paint(self, items: list[Item]) -> None:
        """Draw ``items``, which are in draw order."""
        surfaces = [surface for item in items for surface in self._surfaces(item)]
        front = [surface for surface in surfaces if surface.item.base is None]
        decals = [surface for surface in surfaces if surface.item.base is not None]
        if not front:
            return  # without a solid surface there are no decals either
        stack, look = Stack(front), self._look(front)
        shown = self._solids(stack, look)
        entries = shown[shown < len(stack.place)]
        places = stack.place[entries]
        self.owner[places] = np.array([surface.item.number for surface in front])[stack.number[entries]]
        self.distance[places] = stack.w[entries]
        replaced, applied = self._decals(decals)
        # An opaque solid surface is looked up only where no decal replaces it.
        entries = entries[(look.modes[stack.number[entries]] == "opaque") & ~replaced[places]]
        self.color[stack.place[entries]] = _colors(look, stack, entries)[:, :3]
        for places, colors, blend in reversed(applied):
            self._mix(places, np.where(blend[:, None], colors[:, 3:], 1.0), colors)
        glass = look.modes[stack.number] == "blend"
        entries = np.flatnonzero(glass & (np.arange(len(glass)) < shown[stack.place]))
        entries = entries[::-1]  # from the farthest to the nearest
        colors = _colors(look, stack, entries)
        places = stack.place[entries]
        for chosen in layers(places, np.arange(len(entries))):
            self._mix(places[chosen], colors[chosen, 3:], colors[chosen])

    def _look(self, surfaces: Sequence[Surface]) -> Look:
        look = Look([(surface.plane, surface.item.material) for surface in surfaces], self.recall)
        look.sources = np.array([surface.item.number << 32 | surface.triangle for surface in surfaces], dtype=np.int64)
        return look

    def _solids(self, stack: Stack, look: Look) -> Ints:
        """Find the solid surface of every sample, the entry of the stack or the stack's length."""
        none = len(stack.place)
        shown = np.full(len(self.owner), none)
        entries = np.flatnonzero(look.modes[stack.number] != "blend")
        for layer in layers(stack.place[entries], entries):
            chosen = layer[shown[stack.place[layer]] == none]
            if not len(chosen):
                break
            cutout = look.modes[stack.number[chosen]] == "cutout"
            shown[stack.place[chosen[~cutout]]] = chosen[~cutout]
            chosen = chosen[cutout]
            colors = _colors(look, stack, chosen)
            passed = colors[:, 3] >= look.cutoffs[stack.number[chosen]]
            shown[stack.place[chosen[passed]]] = chosen[passed]
            self.color[stack.place[chosen[passed]]] = colors[passed, :3]
        return shown

    def _decals(self, decals: list[Surface]) -> tuple[Bools, list[tuple[Ints, Array, Bools]]]:
        """Where a decal replaces the colour; and places, colours and "is it mixed" to apply, latest first."""
        replaced = np.zeros(len(self.owner), dtype=np.bool_)
        applied: list[tuple[Ints, Array, Bools]] = []
        if not decals:
            return replaced, applied
        look = self._look(decals)
        number = np.repeat(np.arange(len(decals)), [len(surface.places) for surface in decals])
        place = np.concatenate([surface.places for surface in decals])
        columns = np.concatenate([surface.columns for surface in decals])
        rows = np.concatenate([surface.rows for surface in decals])
        base = np.array([surface.item.base for surface in decals])[number]
        entries = np.flatnonzero(self.owner[place] == base)
        entries = entries[np.lexsort((-number[entries], place[entries]))]
        for layer in layers(place[entries], entries):
            chosen = layer[~replaced[place[layer]]]
            if not len(chosen):
                break
            colors = look.colors(number[chosen], columns[chosen], rows[chosen])
            modes = look.modes[number[chosen]]
            passed = (modes != "cutout") | (colors[:, 3] >= look.cutoffs[number[chosen]])
            chosen, colors, blend = chosen[passed], colors[passed], modes[passed] == "blend"
            replaced[place[chosen[~blend]]] = True
            applied.append((place[chosen], colors, blend))
        return replaced, applied

    def _mix(self, places: Ints, alpha: Array, colors: Array) -> None:
        self.color[places] = alpha * colors[:, :3] + (1 - alpha) * self.color[places]

    def _surfaces(self, item: Item) -> list[Surface]:
        """Where the triangles of ``item`` are present, in the order of the triangles."""
        x0, y0, x1, _ = self.rect
        found = []
        for face in item.shape.faces_in(self.rect):
            plane = face.plane
            if plane is None or not (item.material.double_sided or plane.front != item.shape.mirrored):
                continue
            columns, rows = face.samples(self.rect)
            if not len(columns):
                continue
            present, w = plane.distances(columns, rows, self.near, self.far)
            if len(w):
                columns, rows = columns[present], rows[present]
                places = (rows - y0) * (x1 - x0) + columns - x0
                found.append(Surface(plane, places, columns, rows, w, item, item.shape.faces.index(face)))
        return found


def _colors(look: Look, stack: Stack, entries: Ints) -> Array:
    return look.colors(stack.number[entries], stack.columns[entries], stack.rows[entries])
