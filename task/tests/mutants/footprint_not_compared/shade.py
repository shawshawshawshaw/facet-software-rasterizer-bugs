"""The colour of a surface at a sample (contract, section 4), and the texture values kept (7.6)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .material import Material
from .matrix import Array
from .surface import Ints, Plane, Planes
from .texture import Texture

Keys = NDArray[np.void]
"""The bytes of ``u, v, footprint``. They are rounded from the exact numbers, so equal ones are equal."""


def _keys(arguments: Array) -> Keys:
    joined: Keys = (arguments + 0.0).view("V24").ravel()  # there is only one zero
    return joined


def _place(keys: Keys) -> Keys:
    """The bytes of ``u, v`` alone; keys sorted as a whole are sorted by these as well."""
    return keys.view(np.float64).reshape(-1, 3)[:, :2].copy().view("V16").ravel()


class Values:
    """The values of one texture that were looked up, found by the arguments of the lookup.

    ``runs`` are pairs of sorted keys and values, the longest first. They are never changed, only replaced.
    """

    def __init__(self, texture: Texture, writes: int, runs: list[tuple[Keys, Array]]) -> None:
        self._texture = texture
        self._writes = writes
        self._runs = runs

    def current(self, writes: int, needed: Keys) -> Values:
        """The values of ``needed`` that are still valid after the texture's write number ``writes``."""
        runs = []
        for keys, values in self._runs:
            valid = np.isin(keys, needed, assume_unique=True)
            if writes != self._writes:
                u, v, footprint = keys.view(np.float64).reshape(-1, 3).T
                valid &= ~self._texture._written_since(u, v, footprint, self._writes)
            runs.append((keys[valid], values[valid]))
        return Values(self._texture, writes, runs)

    def get(self, arguments: Array) -> tuple[Keys, Array]:
        """The different keys among the arguments, and the value for each row of ``arguments``."""
        _, first, places = np.unique(
            _place(_keys(arguments)), return_index=True, return_inverse=True
        )
        keys = _keys(arguments)[first]
        result = np.empty((len(keys), 4))
        new = np.ones(len(keys), dtype=np.bool_)
        for run, values in self._runs:
            if len(run):
                short, wanted = _place(run), _place(keys)
                at = np.minimum(np.searchsorted(short, wanted), len(run) - 1)
                known = short[at] == wanted
                keys[known] = run[at[known]]
                result[known] = values[at[known]]
                new &= ~known
        if new.any():
            u, v, footprint = arguments[first[new]].T.copy()
            result[new] = self._texture.lookup(u, v, footprint)
            self._add(keys[new], result[new])
        return keys, result[places]

    def _add(self, keys: Keys, values: Array) -> None:
        while self._runs and len(self._runs[-1][0]) <= 2 * len(keys):
            more, their = self._runs.pop()
            keys, values = np.concatenate([more, keys]), np.concatenate([their, values])
            order = np.argsort(keys)
            keys, values = keys[order], values[order]
        self._runs.append((keys, values))


class Recall:
    """The texture values that the last frame of one renderer needed.

    What a frame finds out becomes part of it only when the frame is complete, by :meth:`accept`. Only the
    textures that the frame asks for are gone through.
    """

    def __init__(self) -> None:
        self._values: dict[Texture, Values] = {}
        self._tiles: dict[Texture, dict[int, Keys]] = {}
        """What the last frame needed: for every texture the keys in each tile."""
        self._textures: dict[int, list[Texture]] = {}
        """The textures that each tile needed."""
        self._current: dict[Texture, Values] = {}
        self._needed: dict[int, dict[Texture, list[Keys]]] = {}
        self._tile = 0

    def begin(self) -> None:
        """A new frame starts; one that was not completed is forgotten."""
        self._current, self._needed = {}, {}

    def tile(self, index: int) -> None:
        """What is asked for from now on is for this tile."""
        self._tile = index
        self._needed[index] = {}

    def values(self, texture: Texture, *arguments: Array) -> Array:
        """The values for ``u``, ``v`` and the footprint, looked up as far as they are not known."""
        if texture not in self._current:
            known = self._values.get(texture)
            if known is None:
                self._current[texture] = Values(texture, texture._writes, [])
            else:
                needed = np.concatenate(list(self._tiles[texture].values()))
                self._current[texture] = known.current(texture._writes, needed)
        keys, result = self._current[texture].get(np.stack(arguments, axis=1))
        self._needed[self._tile].setdefault(texture, []).append(keys)
        return result

    def accept(self) -> None:
        """The frame is complete: its tiles need what was asked for, and the others what they did before."""
        self._values |= self._current
        touched = dict.fromkeys(self._current)
        for index, needed in self._needed.items():
            for texture in self._textures.pop(index, []):
                del self._tiles[texture][index]
                touched[texture] = None
            for texture, keys in needed.items():
                self._tiles.setdefault(texture, {})[index] = np.unique(np.concatenate(keys))
                self._textures.setdefault(index, []).append(texture)
        for texture in touched:
            if not self._tiles[texture]:
                del self._tiles[texture], self._values[texture]
        self.begin()


class Look:
    """What the surfaces of a tile look like, given as pairs of a plane and a material."""

    def __init__(self, surfaces: Sequence[tuple[Plane, Material]], recall: Recall) -> None:
        self._recall = recall
        self._planes = Planes([plane for plane, _ in surfaces])
        materials = [material for _, material in surfaces]
        self.modes = np.array([material.mode for material in materials])
        self.cutoffs = np.array([material.cutoff for material in materials])
        self._tints = np.array([material.color for material in materials])
        textures: dict[Texture | None, int] = {}
        self._texture = np.array([textures.setdefault(m.texture, len(textures)) for m in materials])
        self._textures = list(textures)

    def colors(self, number: Ints, columns: Ints, rows: Ints) -> Array:
        """RGBA of the surface ``number`` at each sample, one row per sample."""
        result: Array = self._planes.colors(number, columns, rows) * self._tints[number]
        used = self._texture[number]
        for k in map(int, np.flatnonzero(np.bincount(used))):
            texture = self._textures[k]
            if texture is not None:
                here = np.flatnonzero(used == k)
                samples = number[here], columns[here], rows[here]
                arguments = self._planes.coordinates(*samples, texture.width, texture.height)
                result[here] *= self._recall.values(texture, *arguments)
        return result
