"""Scenes: a background and objects in draw order."""

from __future__ import annotations

from collections.abc import Sequence

from numpy.typing import ArrayLike

from .material import Material
from .matrix import Array, affine, identity
from .mesh import Mesh


class Object:
    """A mesh placed in a scene. Made by :meth:`Scene.add`; all settable properties may change at any time."""

    __slots__ = ("_id", "_material", "_mesh", "_on", "_scene", "_transform", "_visible")

    def __init__(
        self, scene: Scene, number: int, mesh: Mesh, material: Material, transform: ArrayLike
    ) -> None:
        self._scene = scene
        self._id = number
        self._mesh = mesh
        self._material = material
        self._transform = affine(transform, "transform")
        self._on: Object | None = None
        self._visible = True

    @property
    def id(self) -> int:
        """A number no other object of the scene has or had."""
        return self._id

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def material(self) -> Material:
        return self._material

    @material.setter
    def material(self, value: Material) -> None:
        if not isinstance(value, Material):
            raise ValueError("material must be a Material")
        self._material = value
        self._scene._changed(self)

    @property
    def transform(self) -> Array:
        """From the mesh to the world; a read-only array."""
        return self._transform

    @transform.setter
    def transform(self, value: ArrayLike) -> None:
        self._transform = affine(value, "transform")
        self._scene._changed(self)

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)
        self._scene._changed(self)

    @property
    def on(self) -> Object | None:
        """The object this one is a decal of, if any."""
        return self._on

    @on.setter
    def on(self, value: Object | None) -> None:
        if value is not None and (value is self or value._on is not None or value not in self._scene.objects):
            raise ValueError("a decal must be on another object of its scene that is no decal")
        self._on = value
        self._scene._changed(self)


class Scene:
    """Objects in draw order; see section 5 of the contract for what the order means."""

    def __init__(self, background: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self._objects: list[Object] = []
        self._made = 0
        self._changes: set[Object] = set()
        self._background = _color(background)

    @property
    def background(self) -> tuple[float, float, float]:
        return self._background

    @background.setter
    def background(self, value: Sequence[float]) -> None:
        self._background = _color(value)

    @property
    def objects(self) -> tuple[Object, ...]:
        """All objects in draw order."""
        return tuple(self._objects)

    def add(
        self,
        mesh: Mesh,
        material: Material | None = None,
        transform: ArrayLike | None = None,
        *,
        on: Object | None = None,
        visible: bool = True,
    ) -> Object:
        """Append an object to the draw order."""
        if not isinstance(mesh, Mesh) or not isinstance(material, Material | None):
            raise ValueError("add takes a Mesh and a Material")
        placed = identity() if transform is None else transform
        item = Object(self, self._made, mesh, material or Material(), placed)
        item.on = on
        item.visible = visible
        self._made += 1
        self._objects.append(item)
        self._changed(item)
        return item

    def remove(self, item: Object) -> None:
        self._objects.pop(self._index(item))
        self._changed(item)

    def to_front(self, item: Object) -> None:
        """Make ``item`` the last in the draw order."""
        self._objects.append(self._objects.pop(self._index(item)))

    def to_back(self, item: Object) -> None:
        """Make ``item`` the first in the draw order."""
        self._objects.insert(0, self._objects.pop(self._index(item)))

    def _changed(self, item: Object) -> None:
        """Note that ``item`` has to be drawn again."""
        self._changes.add(item)

    def _take_changes(self) -> set[Object]:
        """The objects that changed since the last call."""
        changes, self._changes = self._changes, set()
        return changes

    def _index(self, item: Object) -> int:
        for index, candidate in enumerate(self._objects):
            if candidate is item:
                return index
        raise ValueError("the object is not in this scene")


def _color(value: Sequence[float]) -> tuple[float, float, float]:
    color = tuple(float(c) for c in value)
    if len(color) != 3 or not all(0 <= c <= 1 for c in color):
        raise ValueError("background must be three numbers between 0 and 1")
    return color[0], color[1], color[2]
