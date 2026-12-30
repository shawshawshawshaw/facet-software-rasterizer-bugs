"""The work of a frame after a small change (contract, 7.3), in scenes with much that has no part in it."""

import gc
import sys
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

import facet as f

RED = f.Material((1, 0, 0, 1))
SMALL = f.quad(0.125, 0.125)
SIZE = 128


def work(call: Callable[[], object]) -> int:
    """The function of the contract."""
    monitoring, events = sys.monitoring, sys.monitoring.events
    count = total = before = 0

    def step(code: object, offset: int) -> None:
        nonlocal count, total, before
        count += 1
        peak = tracemalloc.get_traced_memory()[1]
        if peak - before >= 512:
            total += peak - before
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]

    monitoring.use_tool_id(4, "work")
    monitoring.register_callback(4, events.INSTRUCTION, step)
    gc.collect()
    gc.disable()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    monitoring.set_events(4, events.INSTRUCTION)
    try:
        call()
    finally:
        monitoring.set_events(4, 0)
        step(None, 0)
        tracemalloc.stop()
        gc.enable()
        monitoring.register_callback(4, events.INSTRUCTION, None)
        monitoring.free_tool_id(4)
    return count + total // 32


def at(x: float, y: float, w: float) -> NDArray[Any]:
    return f.translation(x, y, -w)


def soup(corners: NDArray[Any]) -> f.Mesh:
    """Separate triangles, with numbers that are multiples of 2**-20."""
    points = np.round(corners.reshape(-1, 3) * 2**20) / 2**20
    uvs = np.round(np.random.default_rng(8).uniform(0, 1, (len(points), 2)) * 2**20) / 2**20
    return f.Mesh(points, np.arange(len(points)).reshape(-1, 3), uvs)


def check(
    scene: f.Scene,
    item: f.Object,
    change: Callable[[], object],
    *,
    tiles: int,
    objects: int = 1,
    triangles: int = 2,
    values: int = 0,
    size: int = SIZE,
    side: int = 16,
    layers: int = 1,
) -> None:
    """Change ``item``, a quad, and compare the work of the next frame with the sum of the contract.

    At most ``tiles`` tiles, ``side`` samples wide and high, are affected; each is touched by ``objects``
    objects, by ``triangles`` triangles of these, and each of its samples is covered by at most ``layers``
    of them.
    """
    camera = f.Camera(focal=1.5, near=0.125)
    renderer = f.Renderer(scene, camera, size, size, side)
    renderer.render()
    change()
    frames: list[f.Frame] = []
    spent = work(lambda: frames.append(renderer.render()))
    samples = side * side
    tile = 15_000 + 400 * samples + 100 * objects + 4 * len(item.mesh.triangles) * objects
    tile += (2_000 + 4 * samples) * triangles + 400 * samples * layers
    most = 40_000 + 4 * size * size + 40 * values + 15_000 + tiles * tile
    assert spent <= most, (spent, most)
    fresh = f.Renderer(scene, camera, size, size, side).render()
    assert (frames[0].owner == fresh.owner).all()
    assert np.abs(frames[0].color - fresh.color).max() <= 2.01e-5


def test_objects_elsewhere_do_not_count() -> None:
    scene = f.Scene()
    for k in range(3000):
        # Every eighth is behind the eye; the others are in the upper part of the image.
        place = at(0.0234375 * (k % 80) - 0.9375, 0.0078125 * (k // 80) + 0.5, 2 if k % 8 else -2)
        scene.add(SMALL, None, place)
    item = scene.add(SMALL, RED, at(0.25, -0.5, 2))

    def move() -> None:
        item.transform = at(0.3125, -0.5, 2)

    def paint() -> None:
        item.material = f.Material((0, 0, 1, 1))

    def hide() -> None:
        item.visible = False

    for change in (move, paint, lambda: scene.to_back(item), hide):
        check(scene, item, change, tiles=4, size=64)
    # What is invisible or beside the image, before and after, touches no tile.
    check(scene, item, move, tiles=0, size=64)
    item.transform = at(9, 0, 2)
    item.visible = True
    for change in (paint, lambda: scene.to_front(item), lambda: scene.remove(item)):
        check(scene, item, change, tiles=0, size=64)


def test_textures_elsewhere_do_not_count() -> None:
    rng = np.random.default_rng(5)
    scene = f.Scene()
    for k in range(600):
        texture = f.Texture(rng.uniform(0, 1, (1, 1, 4)))
        scene.add(
            SMALL, f.Material(texture=texture), at(0.0703125 * (k % 25) - 0.875, k // 25 / 32 + 0.125, 2)
        )
    item = scene.add(SMALL, RED, at(0.25, -0.5, 2))

    def move() -> None:
        item.transform = at(0.3125, -0.5, 2)

    frame = f.Renderer(scene, f.Camera(focal=1.5, near=0.125), SIZE, SIZE, 16).render()
    check(scene, item, move, tiles=16, side=8, values=int((frame.owner >= 0).sum()))


def test_triangles_elsewhere_do_not_count() -> None:
    n = 200
    x, y = (part.ravel() * 0.03125 - n / 64 for part in np.indices((n, n)))
    z = np.full(n * n, -4.0)
    step = 0.03125
    corners = np.stack([np.stack([x + a, y + b, z], 1) for a, b in ((0, 0), (step, 0), (0, step))], 1)
    scene = f.Scene()
    sheet = scene.add(soup(corners))
    item = scene.add(SMALL, RED, at(0.25, -0.25, 2))

    def move() -> None:
        item.transform = at(0.3125, -0.25, 2)

    # A tile is 16 / 128 * 2 * 4 / 1.5 = 2 / 3 wide at this distance: it meets at most 23 steps each way.
    assert len(sheet.mesh.triangles) == n * n
    check(scene, item, move, tiles=4, objects=2, triangles=23 * 23 + 2, layers=3)


def test_crossing_surfaces_are_ordered_without_repetition() -> None:
    count = 100
    rng = np.random.default_rng(6)
    corners = np.empty((count, 3, 3))
    corners[:, :, :2] = np.array(((-6, -3), (6, -3), (0, 9))) + rng.uniform(-0.125, 0.125, (count, 1, 2))
    corners[:, :, 2] = -3 + rng.uniform(-0.625, 0.625, (count, 3))
    scene = f.Scene()
    texture = f.Texture(rng.uniform(0, 1, (16, 16, 4)))
    scene.add(soup(corners), f.Material((1, 1, 1, 0.25), texture, "cutout"))
    item = scene.add(SMALL, RED, at(0, 0, 1))

    def move() -> None:
        item.transform = at(0.03125, 0, 1)

    # The whole image is one tile, and every value of the cutouts is needed.
    check(
        scene,
        item,
        move,
        tiles=1,
        objects=2,
        triangles=count + 2,
        layers=count + 2,
        values=count * 1024,
        size=32,
        side=32,
    )


def test_earlier_frames_and_other_renderers_do_not_count() -> None:
    scene = f.Scene()
    texture = f.Texture(np.random.default_rng(7).uniform(0, 1, (8, 8, 4)))
    scene.add(f.quad(8, 8), f.Material(texture=texture), at(0, 0, 4))
    item = scene.add(SMALL, RED, at(0.0625, 0.0625, 2))
    others = [f.Renderer(scene, f.Camera(focal=1.5, near=0.125), 32, 32, 16) for _ in range(5)]
    renderer = f.Renderer(scene, f.Camera(focal=1.5, near=0.125), 64, 64, 8)
    for k in range(200):
        item.transform = at(0.0625 + (k % 4) / 64, 0.0625, 2)
        if k < 199:
            renderer.render()
        for other in others:
            other.render()
    spent = work(renderer.render)
    # Of 64 tiles at most 4 are redrawn, each with 2 objects and 4 triangles in up to 3 layers.
    tile = 15_000 + 400 * 64 + 200 + 16 + 4 * (2_000 + 4 * 64) + 400 * 64 * 3
    most = 40_000 + 4 * 4096 + 40 * 4096 + 15_000 + 4 * tile
    assert spent <= most, (spent, most)
