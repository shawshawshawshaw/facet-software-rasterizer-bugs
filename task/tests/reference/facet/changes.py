"""Who has to be told of a change: renderers look only at what changed since their last frame."""

from __future__ import annotations

from weakref import WeakSet


class Changes[T]:
    """What changed since a renderer's last frame."""

    __slots__ = ("__weakref__", "items")

    def __init__(self) -> None:
        self.items: dict[T, None] = {}


class Listeners[T]:
    """The renderers that look at something. It does not keep them alive."""

    __slots__ = ("_all",)

    def __init__(self) -> None:
        self._all: WeakSet[Changes[T]] = WeakSet()

    def add(self, changes: Changes[T]) -> None:
        self._all.add(changes)

    def tell(self, item: T) -> None:
        for changes in self._all:
            changes.items[item] = None
