"""Decisions that are exact (contract, 1.5): equal and nearly equal distances, the grid, mirrored sides."""

import itertools

import numpy as np
from numpy.typing import NDArray

import facet as f

Array = NDArray[np.float64]
RED, GREEN = f.Material((1, 0, 0, 1)), f.Material((0, 1, 0, 1))
BLUE = f.Material((0, 0, 1, 1))
CAMERA = f.Camera(focal=2.0, near=0.5, far=100.0)
"""With an image 64 x 64, the point (x, y, -1) lies at X = 32 + 64x, Y = 32 - 64y, without any rounding."""


def draw(scene: f.Scene, camera: f.Camera = CAMERA) -> f.Frame:
    return f.Renderer(scene, camera, 64, 64).render()


def close(found: Array, expected: object) -> bool:
    return bool(np.allclose(found, np.asarray(expected, dtype=np.float64), rtol=0, atol=1.1e-5))


def on_plane(points: list[tuple[float, float]], triangles: list[tuple[int, int, int]]) -> f.Mesh:
    """Points of the plane z = x/4 + y/8; with dyadic x and y they lie on it exactly."""
    return f.Mesh([(x, y, x / 4 + y / 8) for x, y in points], triangles)


def cuts() -> list[tuple[f.Mesh, Array]]:
    """One plane, cut into triangles in three ways; the last one is given at half the size."""
    square = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    fan = [(-0.75, -1.25), (1.25, -0.75), (0.75, 1.25), (-1.25, 0.75), (0.25, -0.375)]
    half = [(-0.5, -0.625), (0.625, -0.5), (0.5, 0.625), (-0.625, 0.5)]
    return [
        (on_plane(square, [(0, 1, 2), (0, 2, 3)]), f.identity()),
        (on_plane(fan, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]), f.identity()),
        (on_plane(half, [(0, 1, 3), (1, 2, 3)]), f.scaling(2, 2, 2)),
    ]


def test_sheets_in_one_plane_are_seen_in_draw_order() -> None:
    # Affine maps keep points of one plane in one plane, so the distances stay equal under any transform.
    for turn in (0, 37, -51):
        placed = f.translation(0.1, -0.05, -3.3) @ f.rotation("y", turn) @ f.rotation("x", 0.6 * turn)
        parts = [(mesh, placed @ own) for mesh, own in cuts()]
        masks = []
        for mesh, transform in parts:
            scene = f.Scene()
            scene.add(mesh, RED, transform)
            masks.append(draw(scene).owner >= 0)
        assert (masks[0] & masks[1] & masks[2]).sum() > 500
        for order in itertools.permutations(range(3)):
            scene = f.Scene()
            expected = np.full((64, 64), -1)
            for k in order:
                expected[masks[k]] = scene.add(parts[k][0], (RED, GREEN, BLUE)[k], parts[k][1]).id
            assert (draw(scene).owner == expected).all(), (turn, order)


def test_the_example_of_the_contract() -> None:
    # Both triangles lie in w = 2 + x/3.
    first = f.Mesh([(0, 0, -2), (3, 0, -3), (0, 3, -2)], [(0, 1, 2)])
    second = f.Mesh([(-3, -1, -1), (6, -1, -4), (0, 5, -2)], [(0, 1, 2)])
    camera = f.Camera(focal=2.0, near=0.1, far=100.0)
    for order in ((first, second), (second, first)):
        scene = f.Scene()
        covered = []
        for mesh in order:
            alone = f.Scene()
            alone.add(mesh)
            covered.append(draw(alone, camera).owner >= 0)
            scene.add(mesh)
        both = covered[0] & covered[1]
        assert both.sum() > 100
        assert (draw(scene, camera).owner[both] == scene.objects[1].id).all()


def test_glass_in_the_plane_of_a_sheet() -> None:
    placed = f.translation(0, 0, -3) @ f.rotation("y", 33)
    (square, _), (fan, _), _ = cuts()
    scene = f.Scene()
    scene.add(square, f.Material((1, 1, 1, 1)), placed)
    red = scene.add(fan, f.Material((1, 0, 0, 0.5), mode="blend"), placed)
    green = scene.add(fan, f.Material((0, 1, 0, 0.5), mode="blend"), placed)
    base = draw(scene).owner == scene.objects[0].id
    alone = f.Scene()
    alone.add(fan, RED, placed)
    both = base & (draw(alone).owner >= 0)
    assert both.sum() > 500
    # Both panes are later than the sheet; of the two, the later one is mixed last.
    assert close(draw(scene).color[both], (0.5, 0.75, 0.25))
    scene.to_front(red)
    assert close(draw(scene).color[both], (0.75, 0.5, 0.25))
    # A pane that is earlier than the equally distant sheet is not seen.
    scene.to_back(green)
    assert close(draw(scene).color[both], (1, 0.5, 0.5))
    scene.to_back(red)
    assert close(draw(scene).color[both], (1, 1, 1))


def level(z: float) -> f.Mesh:
    """A square at height z that covers the middle of the image."""
    return f.Mesh([(-0.5, -0.5, z), (0.5, -0.5, z), (0.5, 0.5, z), (-0.5, 0.5, z)], [(0, 1, 2), (0, 2, 3)])


def test_a_difference_in_the_last_place_decides() -> None:
    ulp = 2.0**-52
    moved = f.translation(0, 0, -1)
    # The sum -(1 + 2^-52) - 1 is no double: as doubles it rounds to -2, but it is farther than 2.
    cases = [
        ((level(-2.0), f.identity()), (level(-2.0 - 2 * ulp), f.identity()), CAMERA),
        ((level(-2.0), f.identity()), (level(-1.0 - ulp), moved), CAMERA),
        ((level(-1.0), f.identity()), (level(-1.0 - ulp), f.identity()), f.Camera(moved, focal=2.0)),
    ]
    for near, far, camera in cases:
        for later_is_near in (True, False):
            scene = f.Scene()
            parts = [(far, GREEN), (near, RED)] if later_is_near else [(near, RED), (far, GREEN)]
            for (mesh, placed), material in parts:
                scene.add(mesh, material, placed)
            assert close(draw(scene, camera).color[24:40, 24:40], (1, 0, 0))
    # And a sum that is the same number gives way to the draw order.
    for order in ((RED, GREEN), (GREEN, RED)):
        scene = f.Scene()
        scene.add(level(-2.0), order[0])
        scene.add(level(-1.0), order[1], moved)
        assert close(draw(scene).color[24:40, 24:40], order[1].color[:3])


def test_glass_and_the_last_place() -> None:
    moved = f.translation(0, 0, -1)
    pane = f.Material((0, 0, 1, 0.5), mode="blend")
    behind, before = level(-1.0 - 2.0**-52), level(-1.0 + 2.0**-53)
    for mesh, seen in ((behind, (1, 0, 0)), (before, (0.5, 0, 0.5))):
        for glass_first in (True, False):
            scene = f.Scene()
            parts = [(mesh, pane, moved), (level(-2.0), RED, f.identity())]
            for part in parts if glass_first else parts[::-1]:
                scene.add(*part)
            assert close(draw(scene).color[24:40, 24:40], seen), (seen, glass_first)


def test_near_and_far_are_compared_exactly() -> None:
    moved = f.translation(0, 0, -1)
    below, above = 1.0 - 2.0**-53, 1.0 + 2.0**-52
    ends = f.Camera(focal=2.0, near=0.5, far=2.0)
    starts = f.Camera(focal=2.0, near=2.0, far=9.0)
    short = f.Camera(focal=2.0, near=0.5, far=float(np.nextafter(2.0, 0.0)))
    for mesh, placed, camera, present in (
        (level(-1.0), moved, ends, True),
        (level(-above), moved, ends, False),
        (level(-1.0), moved, starts, True),
        (level(-below), moved, starts, False),
        (level(-2.0), f.identity(), short, False),
    ):
        scene = f.Scene()
        scene.add(mesh, RED, placed)
        assert (draw(scene, camera).owner[24:40, 24:40] == (0 if present else -1)).all()


def test_points_are_snapped_to_the_grid_with_halves_up() -> None:
    # A rectangle from X = 23.5 + 1/512 to 40.5 + 1/512 and from Y = 27.5 + 1/512 to 36.5 + 1/512. Each of
    # these is halfway between two points of the grid and goes to the higher one, k.5 + 1/256: the samples
    # of column 23 and row 27 stay outside, those of column 40 and row 36 are inside. A hair lower, each
    # goes to k.5: now the samples of column 23 and row 27 lie on a left and a top edge and are inside,
    # those of column 40 and row 36 lie on a right and a bottom edge and are not.
    left, right = (23.5 + 1 / 512 - 32) / 64, (40.5 + 1 / 512 - 32) / 64
    top, bottom = (32 - 27.5 - 1 / 512) / 64, (32 - 36.5 - 1 / 512) / 64
    for hair, rows, columns in ((False, (28, 37), (24, 41)), (True, (27, 36), (23, 40))):
        x0, x1, y0, y1 = left, right, top, bottom
        if hair:  # a smaller X is a smaller x, a smaller Y is a larger y
            x0, x1 = float(np.nextafter(x0, -1)), float(np.nextafter(x1, -1))
            y0, y1 = float(np.nextafter(y0, 1)), float(np.nextafter(y1, 1))
        scene = f.Scene()
        corners = [(x0, y1, -1), (x1, y1, -1), (x1, y0, -1), (x0, y0, -1)]
        scene.add(f.Mesh(corners, [(0, 1, 2), (0, 2, 3)]), RED)
        expected = np.full((64, 64), -1)
        expected[rows[0] : rows[1], columns[0] : columns[1]] = 0
        assert (draw(scene).owner == expected).all(), hair


def test_snapping_sees_what_the_transform_adds_exactly() -> None:
    # The corners are halfway between grid points, as above, and the transform moves them by 2^-80 to the
    # left and up: all go to the lower grid point. Added in double precision, the move would be lost.
    left, right = (23.5 + 1 / 512 - 32) / 64, (40.5 + 1 / 512 - 32) / 64
    top, bottom = (32 - 27.5 - 1 / 512) / 64, (32 - 36.5 - 1 / 512) / 64
    corners = [(left, bottom, 0), (right, bottom, 0), (right, top, 0), (left, top, 0)]
    mesh = f.Mesh(corners, [(0, 1, 2), (0, 2, 3)])
    moved = f.translation(-(2.0**-80), 2.0**-80, -1)
    expected = np.full((64, 64), -1)
    expected[27:36, 23:40] = 0
    for placed, camera in ((moved, CAMERA), (f.identity(), f.Camera(moved, focal=2.0, near=0.5))):
        scene = f.Scene()
        scene.add(mesh, RED, placed)
        assert (draw(scene, camera).owner == expected).all()


def test_a_mirrored_solid_still_shows_its_outside() -> None:
    one_sided = f.Material((1, 0, 0, 1), double_sided=False)
    placed = f.translation(0.1, -0.2, -3) @ f.rotation("y", 35) @ f.rotation("x", 25)
    pictures = []
    for flip in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1)):
        scene = f.Scene()
        scene.add(f.box(), one_sided, placed @ f.scaling(*flip))
        pictures.append(draw(scene))
    assert (pictures[0].owner == 0).sum() > 200
    for frame in pictures[1:]:
        assert (frame.owner == pictures[0].owner).all()
        assert np.allclose(frame.distance, pictures[0].distance, rtol=2e-6, atol=0)


def test_a_mirrored_view_keeps_the_front() -> None:
    one_sided = f.Material((1, 0, 0, 1), double_sided=False)
    for turn, seen in ((0, True), (180, False)):
        scene = f.Scene()
        scene.add(f.quad(), one_sided, f.translation(0, 0, -2) @ f.rotation("y", turn))
        for flip in ((-1, 1, 1), (1, -1, 1)):
            owner = draw(scene, f.Camera(f.scaling(*flip), focal=2.0)).owner
            assert (owner[32, 32] == 0) == seen
