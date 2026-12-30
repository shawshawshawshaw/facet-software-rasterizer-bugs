"""Frames after changes: they equal those of a new renderer, and only tiles with changes are redrawn."""

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

import facet as f

RED = f.Material((1, 0, 0, 1))
GREEN = f.Material((0, 1, 0, 1))
GLASS = f.Material((0, 0, 1, 0.5), mode="blend")


def at(x: float, y: float, w: float) -> NDArray[Any]:
    return f.translation(x, y, -w)


class Checked:
    """A renderer that compares each of its frames with the previous one and with a new renderer's."""

    def __init__(self, scene: f.Scene, camera: f.Camera, width: int = 96, height: int = 64) -> None:
        self.renderer = f.Renderer(scene, camera, width, height, 16)
        self.last: list[NDArray[Any]] = []
        self.step()

    def step(self) -> set[tuple[int, int]]:
        """Columns and rows of the tiles redrawn."""
        r = self.renderer
        frame = r.render()
        fresh = f.Renderer(r.scene, r.camera, *r.size, 16).render()
        assert np.array_equal(frame.owner, fresh.owner)
        assert np.allclose(frame.color, fresh.color, rtol=0, atol=1e-5)
        assert np.allclose(frame.distance, fresh.distance, rtol=1e-6, atol=0)
        same = np.ones(frame.owner.shape, dtype=bool)
        for x, y, w, h in frame.tiles:
            same[y : y + h, x : x + w] = False
        now = [frame.color, frame.distance, frame.owner]
        for old, new in zip(self.last, now, strict=False):
            assert np.array_equal(old[same], new[same])
        self.last = [array.copy() for array in now]
        for array in now:
            array[...] = 9  # the frame is ours, this must not matter
        assert list(frame.tiles) == sorted(frame.tiles, key=lambda t: (t[1], t[0]))
        return {(x // 16, y // 16) for x, y, _, _ in frame.tiles}


def test_every_kind_of_change_is_seen_where_it_is() -> None:
    camera = f.Camera(focal=2.0, near=0.5, far=100.0)
    scene = f.Scene((0.2, 0.2, 0.2))
    texture = f.Texture(np.random.default_rng(1).uniform(0, 1, (16, 16, 4)))
    # One pixel is 1/64 at distance 1. Tiles are 16 pixels wide, the image is 6 x 4 tiles.
    left = scene.add(f.quad(0.1, 0.1), RED, at(-0.62, 0.38, 1))
    wall = scene.add(f.quad(0.4, 0.4), f.Material(texture=texture), at(0.5, -0.2, 1))
    mark = scene.add(f.quad(0.1, 0.1), GREEN, at(0.38, -0.12, 1), on=wall)
    pane = scene.add(f.quad(0.1, 0.1), GLASS, at(0.38, -0.12, 0.9))
    checked = Checked(scene, camera)
    corner = {(0, 0)}
    over_left = {(0, 0), (1, 0), (0, 1), (1, 1)}
    right = set(itertools.product((3, 4, 5), (1, 2, 3)))
    place = left.transform
    plain = left.material

    def swap(item: f.Object, name: str, value: object) -> Callable[[], None]:
        return lambda: setattr(item, name, value)

    steps: list[tuple[Callable[[], object], set[tuple[int, int]], bool]] = [
        (lambda: None, set(), False),
        (swap(left, "transform", at(-0.5, 0.25, 1)), over_left, True),
        (swap(left, "transform", place), over_left, True),
        (swap(left, "transform", np.array(place)), set(), False),
        (swap(left, "material", GREEN), corner, True),
        (swap(left, "material", f.Material((0, 1, 0, 1))), set(), False),
        (swap(left, "visible", False), corner, True),
        (swap(left, "material", plain), set(), False),
        (swap(left, "visible", True), corner, True),
        (lambda: scene.to_front(left), set(), False),
        (lambda: scene.to_front(mark), right, False),
        (lambda: scene.to_front(wall), right, False),
        (lambda: scene.to_back(wall), right, False),
        (lambda: texture.write(3, 5, np.zeros((7, 9, 4))), right, True),
        (lambda: texture.write(0, 0, np.ones((1, 1, 4))), right, True),
        (swap(mark, "on", None), right, False),
        (swap(mark, "on", wall), right, False),
        (swap(wall, "material", GLASS), right, True),
        (swap(wall, "material", RED), right, True),
        (swap(pane, "visible", False), right, True),
        (lambda: scene.remove(wall), right, True),
        (lambda: scene.remove(scene.add(f.quad(3, 3), None, at(0, 0, 1))), set(), False),
        (lambda: scene.remove(left), corner, True),
    ]
    for number, (change, allowed, needed) in enumerate(steps):
        change()
        tiles = checked.step()
        assert tiles <= allowed, f"step {number}: {sorted(tiles - allowed)}"
        assert tiles or not needed, f"step {number}"
    scene.background = (0.7, 0.7, 0.7)
    checked.step()
    assert np.allclose(checked.last[0][0, 0], 0.7, rtol=0, atol=1.1e-5)
    checked.renderer.camera = f.Camera(focal=2.0, near=0.5, far=100.0)
    assert not checked.step()
    checked.renderer.camera = f.Camera(focal=1.0, near=0.5, far=100.0)
    checked.step()


def test_equal_surfaces_change_places() -> None:
    scene = f.Scene()
    items = [scene.add(f.quad(), material, at(0, 0, 2)) for material in (RED, GREEN)]
    checked = Checked(scene, f.Camera())
    scene.to_front(items[0])
    checked.step()
    assert (checked.last[2][32, 48] == items[0].id).all()
    scene.to_back(items[0])
    checked.step()
    assert (checked.last[2][32, 48] == items[1].id).all()


def test_two_renderers_of_one_scene() -> None:
    scene = f.Scene()
    texture = f.checker(16, 4)
    item = scene.add(f.quad(), f.Material(texture=texture), at(0, 0, 3))
    one, two = Checked(scene, f.Camera()), Checked(scene, f.Camera(focal=1.0), 64, 64)
    for k in range(4):
        item.transform = at(0.2 * k - 0.5, 0, 3)
        one.step()
        texture.write(k, 0, np.zeros((2, 1, 4)))
        one.step()
        if k % 2:
            two.step()


def test_writes_reach_all_levels() -> None:
    rng = np.random.default_rng(3)
    for width, height in ((16, 16), (32, 2), (1, 8)):
        texture = f.Texture(rng.uniform(0, 1, (height, width, 4)))
        for _ in range(20):
            x, y = int(rng.integers(width)), int(rng.integers(height))
            w, h = int(rng.integers(1, width - x + 1)), int(rng.integers(1, height - y + 1))
            texture.write(x, y, rng.uniform(0, 1, (h, w, 4)))
            fresh = f.Texture(texture.level(0))
            for k in range(fresh.levels):
                assert np.allclose(texture.level(k), fresh.level(k), rtol=0, atol=1e-5)


def test_random_changes() -> None:
    rng = np.random.default_rng(4)
    texture = f.Texture(rng.uniform(0, 1, (8, 8, 4)))
    materials = [RED, GLASS, f.Material(texture=texture), f.Material(texture=texture, mode="cutout")]
    meshes = [f.quad(0.6, 0.6), f.box(0.5, 0.5, 0.5), f.floor(3, 2)]

    def place() -> NDArray[Any]:
        x, y, w = (float(rng.uniform(*ends)) for ends in ((-1.5, 1.5), (-1, 1), (0.2, 4)))
        turn = f.rotation("xyz"[rng.integers(3)], float(rng.uniform(0, 360)))
        result: NDArray[Any] = at(x, y, w) @ turn
        return result

    for _ in range(4):
        scene = f.Scene()
        for _ in range(8):
            base = scene.objects[0] if scene.objects and rng.random() < 0.3 else None
            scene.add(meshes[rng.integers(3)], materials[rng.integers(4)], place(), on=base)
        checked = Checked(scene, f.Camera(near=0.1), 80, 64)
        for _ in range(25):
            item = scene.objects[rng.integers(len(scene.objects))]
            kind = rng.integers(7)
            if kind <= 1:
                item.transform = place()
            elif kind == 2:
                item.material = materials[rng.integers(4)]
            elif kind == 3:
                item.visible = not item.visible
            elif kind == 4:
                scene.to_front(item)
            elif kind == 5:
                scene.to_back(item)
            else:
                texture.write(int(rng.integers(8)), 2, rng.uniform(0, 1, (3, 1, 4)))
            checked.step()
