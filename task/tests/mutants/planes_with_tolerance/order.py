"""The surfaces of a tile at its samples, from near to far (contract, 5.7)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from .matrix import Array
from .surface import Ints, Plane


@dataclass(frozen=True)
class Hits:
    """The samples of a tile at which one triangle is present, as places in the flattened tile."""

    plane: Plane
    places: Ints
    columns: Ints
    rows: Ints
    w: Array


class Stack:
    """Every sample of every surface in one list, sorted by sample and then from near to far.

    Of equally distant surfaces the later one comes first; "later" is the order of the list given.
    An entry is the sample ``columns``, ``rows`` of the surface ``number``, at the tile's ``place``.
    """

    def __init__(self, surfaces: Sequence[Hits]) -> None:
        number = np.repeat(np.arange(len(surfaces)), [len(hits.places) for hits in surfaces])
        place = np.concatenate([hits.places for hits in surfaces])
        columns = np.concatenate([hits.columns for hits in surfaces])
        rows = np.concatenate([hits.rows for hits in surfaces])
        w = np.concatenate([hits.w for hits in surfaces])
        by = np.lexsort((w, place))
        apart = (np.diff(place[by]) != 0) | (np.diff(w[by]) > 1e-9 * w[by][1:])
        group = np.empty(len(w), dtype=np.int64)
        group[by] = np.cumsum(np.concatenate([[True], apart]))
        order = np.lexsort((-number, group, place))
        self.number, self.place, self.w = number[order], place[order], w[order]
        self.columns, self.rows = columns[order], rows[order]


def _settled(
    surfaces: Sequence[Hits], order: Ints, number: Ints, place: Ints, w: Array, columns: Ints, rows: Ints
) -> Ints:
    """``order``, corrected where different planes have distances that round to the same number."""
    planes: dict[tuple[int, ...], int] = {}
    plane = np.array([planes.setdefault(h.plane.key, len(planes)) for h in surfaces])[number[order]]
    tied = (np.diff(place[order]) == 0) & (np.diff(w[order]) == 0)
    run = np.cumsum(np.concatenate([[True], ~tied])) - 1
    mixed = np.zeros(len(order), dtype=np.bool_)
    mixed[run[1:][tied & (np.diff(plane) != 0)]] = True
    unsure = np.flatnonzero(mixed[run])
    if not len(unsure):
        return order
    entries = order[unsure]
    keys = np.array(list(planes), dtype=object)[plane[unsure]]
    inverse = keys[:, 0] * columns[entries] + keys[:, 1] * rows[entries] + keys[:, 2]
    # Two different quotients d / inverse are at least 1 / inverse**2 apart, so these differ as well.
    shift = 2 * int(inverse.max()).bit_length() + 1
    _, exact = np.unique((keys[:, 3] << shift) // inverse, return_inverse=True)
    result = order.copy()
    result[unsure] = entries[np.lexsort((-number[entries], exact, run[unsure]))]
    return result


def depths(places: Ints) -> Ints:
    """For a list in which equal places are neighbours: how many of the same place precede each entry."""
    starts = np.flatnonzero(np.diff(places, prepend=-1))
    result: Ints = np.arange(len(places)) - np.repeat(starts, np.diff(starts, append=len(places)))
    return result


def layers(places: Ints, entries: Ints) -> Iterator[Ints]:
    """``entries``, whose places are ``places``: the first of every place, then the second of each, ..."""
    depth = depths(places)
    order = np.argsort(depth, kind="stable")
    start = 0
    for end in map(int, np.cumsum(np.bincount(depth))):
        yield entries[order[start:end]]
        start = end
