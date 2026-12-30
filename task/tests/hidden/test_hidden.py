"""Hidden tests. BASIS.md names the statement of the contract behind every one of them."""

import itertools
import math
import os
import time
from dataclasses import replace
from fractions import Fraction

import facet as f
import model
import numpy as np
import pytest
from scenes import Counted, patch, random_scene
from work import Sizes, limit, work

SEED = 100_000 * int(os.environ.get("HIDDEN_SEED", "0"))
PIXEL = f.Camera(focal=2.0, near=0.5, far=100.0)
"""With an image 64 pixels high, a point at distance 1 lies 64 * (x, -y) pixels from the image's centre."""


def compare(frame, expected, what="cdo"):
    """Compare a frame with the model: exactly who is shown (1.5), values up to rounding (1.6)."""
    sure = expected.decided
    if "o" in what:
        wrong = sure & (frame.owner != expected.owner)
        assert not wrong.any(), f"owner differs at {wrong.sum()} samples, first (row, column) {first(wrong)}"
    if "d" in what:
        same = frame.distance == expected.distance
        close = np.isfinite(frame.distance) & np.isfinite(expected.distance)
        same[close] |= (
            np.abs(frame.distance[close] - expected.distance[close]) <= 1.01e-6 * expected.distance[close]
        )
        wrong = sure & ~same
        assert not wrong.any(), f"distance differs at {wrong.sum()} samples, first {first(wrong)}"
    if "c" in what:
        wrong = expected.certain & ~(np.abs(frame.color - expected.color).max(axis=2) <= 1.01e-5)
        assert not wrong.any(), f"color differs at {wrong.sum()} samples, first {first(wrong)}"


def first(mask):
    return tuple(np.argwhere(mask)[0].tolist())


def check(scene, camera, width=64, height=64, tile=16, what="co", least=0.95):
    """Render with a new renderer and compare with the model."""
    expected = model.render(scene, camera, width, height)
    assert expected.certain.mean() >= least, "the test itself is unsuitable"
    frame = f.Renderer(scene, camera, width, height, tile).render()
    compare(frame, expected, what)
    return frame


def noise(rng, width, height, wrap="repeat", alpha=None):
    pixels = rng.uniform(0, 1, (height, width, 4))
    pixels[:, :, 3] = rng.uniform(0, 1, (height, width)) if alpha is None else alpha
    return f.Texture(pixels, wrap)


def at(x, y, w):
    return f.translation(x, y, -w)


def colored(rng, mesh):
    return f.Mesh(mesh.positions, mesh.triangles, mesh.uvs, rng.uniform(0, 1, (len(mesh.positions), 4)))


def flat(points, triangles=None, colors=None, w=1.0):
    """A mesh from pixel positions relative to the image's centre, for the camera PIXEL and height 64."""
    positions = [(x / 64 * w, -y / 64 * w, -w) for x, y in points]
    return f.Mesh(positions, triangles or [(0, 1, 2)], colors=colors)


# ---------------------------------------------------------------------------------------------------


def test_01_perspective_attributes():
    rng = np.random.default_rng(1)
    # Magnified textures: every sample reads level 0, so only the texture coordinates matter.
    for turn, axis in ((70, "y"), (-55, "y"), (75, "x"), (-40, "x")):
        scene = f.Scene((0.2, 0.2, 0.2))
        scene.add(f.quad(2, 2), f.Material(texture=noise(rng, 4, 4)), at(0, 0, 1.6) @ f.rotation(axis, turn))
        check(scene, f.Camera())
    # Vertex colours, all four channels (alpha decides through a blend).
    for turn in (80, -65):
        scene = f.Scene((0.9, 0.1, 0.5))
        placed = at(0, 0, 1.4) @ f.rotation("y", turn) @ f.rotation("z", 20)
        scene.add(colored(rng, f.quad(2, 2)), f.Material(mode="blend"), placed)
        check(scene, f.Camera())
    # A known point: halfway across the screen is not halfway along the surface.
    scene = f.Scene()
    ends = [(-1, -1, -1), (3, -3, -3), (3, 3, -3), (-1, 1, -1)]
    shades = [(0, 0, 0, 1), (1, 1, 1, 1), (1, 1, 1, 1), (0, 0, 0, 1)]
    scene.add(f.Mesh(ends, [(0, 1, 2), (0, 2, 3)], colors=shades))
    frame = f.Renderer(scene, f.Camera(focal=1.0), 65, 65).render()
    assert abs(frame.color[32, 32, 0] - 0.25) < 1e-5
    assert abs(frame.distance[32, 32] - 1.5) < 2e-6
    # The attributes come from the vertices before the cut.
    scene = f.Scene((0.3, 0.3, 0.3))
    scene.add(colored(rng, f.floor(12, 3)), f.Material(texture=noise(rng, 2, 2)), f.translation(0, -0.4, 0))
    check(scene, f.Camera(near=0.3))
    # Coordinates far from 0.
    scene = f.Scene()
    q = f.quad(2, 2)
    far = f.Mesh(q.positions, q.triangles, q.uvs * 1.5 - (7013.25, -4021.5))
    scene.add(far, f.Material(texture=noise(rng, 8, 8)), at(0, 0, 1.5) @ f.rotation("y", 50))
    check(scene, f.Camera())


def test_02_texture_level():
    rng = np.random.default_rng(2)
    # A plane that is seen from the front: one level for all, fractions included.
    for size in (3.0, 1.31, 0.77, 0.2, 0.02):
        scene = f.Scene()
        scene.add(f.quad(size, size), f.Material(texture=noise(rng, 64, 64)), at(0, 0, 1.5))
        check(scene, f.Camera())
    # Slanted planes: the level changes from sample to sample; the larger direction counts.
    for wrap, (width, height) in itertools.product(
        ("repeat", "clamp"), ((64, 64), (128, 8), (4, 256), (1, 32))
    ):
        scene = f.Scene((0.5, 0.5, 0.5))
        texture = noise(rng, width, height, wrap)
        placed = at(0.1, -0.2, 2) @ f.rotation("x", -72) @ f.rotation("z", 25)
        scene.add(f.quad(3, 3, 1.7), f.Material(texture=texture), placed)
        check(scene, f.Camera())
    # A floor up to the horizon, cut at the near plane.
    scene = f.Scene((0.1, 0.2, 0.3))
    scene.add(f.floor(400, 300), f.Material(texture=noise(rng, 32, 32)), f.translation(0.3, -0.7, 0))
    check(scene, f.Camera(f.rotation("y", 13), near=0.05))
    # Triangles of a few samples; neighbouring samples belong to other triangles.
    scene = f.Scene()
    points = rng.uniform(-1, 1, (120, 3)) * (1, 1, 0.3) + (0, 0, -2)
    faces = [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(40)]
    for k in range(1, 3):
        points[k::3] = points[::3] + rng.normal(0, 0.05, (40, 3))
    mesh = f.Mesh(points, faces, rng.uniform(-2, 2, (120, 2)))
    scene.add(mesh, f.Material(texture=noise(rng, 64, 32)))
    check(scene, f.Camera())
    # Reading between texels on both sides of the borders.
    for wrap in ("repeat", "clamp"):
        scene = f.Scene()
        q = f.quad(2, 2)
        mesh = f.Mesh(q.positions, q.triangles, q.uvs * 3 - 1.5)
        scene.add(mesh, f.Material(texture=noise(rng, 4, 2, wrap)), at(0, 0, 1.5))
        check(scene, f.Camera())


def both_ways(parts, camera, width=64, height=48, what="cdo"):
    """Render these objects in this draw order and in the reverse one."""
    for objects in (parts, parts[::-1]):
        scene = f.Scene((0.5, 0.5, 0.5))
        for part in objects:
            scene.add(*part)
        check(scene, camera, width, height, what=what)


def paint(rng, alpha=None):
    color = (*rng.uniform(0, 1, 3).tolist(), 1.0 if alpha is None else alpha)
    return f.Material(color, mode="opaque" if alpha is None else "blend")


def patches(rng, placed, count=4):
    """Patches of one wall: all in the plane z = 0 of ``placed``, cut into different triangles."""
    return [(patch(rng), paint(rng, 0.5 if k == 2 else None), placed) for k in range(count)]


def test_03_nearest_and_equal():
    rng = np.random.default_rng(3)
    red, blue = f.Material((1, 0, 0, 1)), f.Material((0, 0, 1, 1))
    glass = f.Material((0, 1, 0, 0.5), mode="blend")
    camera = f.Camera(focal=1.5)

    # The example of 5.7: two triangles of one plane, the later one shows wherever both are present.
    first_one = [(0, 0, -2), (3, 0, -3), (0, 3, -2)]
    second = [(-3, -1, -1), (6, -1, -4), (0, 5, -2)]
    pair = [f.Mesh(first_one, [(0, 1, 2)]), f.Mesh(second, [(0, 1, 2)])]
    for materials in (
        (red, blue),
        (blue, red),
        (red, glass),
        (glass, red),
        (glass, f.Material(mode="blend")),
    ):
        both_ways([(pair[0], materials[0]), (pair[1], materials[1])], camera)
    for points in (first_one + second, second + first_one):  # one mesh: the higher index is later
        colors = [(1, 0, 0, 1)] * 3 + [(0, 0, 1, 1)] * 3
        scene = f.Scene()
        scene.add(f.Mesh(points, [(0, 1, 2), (3, 4, 5)], colors=colors))
        check(scene, camera, 64, 48)

    # One wall made of patches of different sizes, turned by a real rotation.
    for turn in ((35, 20), (-50, 8), (12, -65)):
        placed = at(0.1, -0.05, 2.2) @ f.rotation("y", turn[0]) @ f.rotation("x", turn[1])
        parts = patches(rng, placed, 5)
        for order in (range(5), reversed(range(5)), rng.permutation(5), rng.permutation(5)):
            scene = f.Scene((0.5, 0.5, 0.5))
            for k in order:
                scene.add(*parts[k])
            check(scene, f.Camera(), what="cdo")
    # An upright wall in the world, patches shifted and stretched at will, seen at an angle.
    view = f.look_at((1.3, 0.9, 2.7), (0.1, 0.05, -0.2))
    wall = [
        (f.quad(1.7, 1.1), paint(rng), f.translation(0.13, 0.07, -0.3)),
        (patch(rng), paint(rng), f.translation(-0.41, 0.29, -0.3) @ f.scaling(0.9, 0.7, 1)),
        (f.quad(0.6, 1.9), paint(rng, 0.5), f.translation(0.37, -0.23, -0.3)),
        (patch(rng), paint(rng), f.translation(0.21, -0.11, -0.3) @ f.rotation("z", 31)),
    ]
    both_ways(wall, f.Camera(view), 64, 64)
    # Floor tiles that overlap their neighbours: any turn about the upright axis, one height.
    for eye in ((0.3, 1.7, 3.1), (-2.2, 0.8, 1.9)):
        tiles = [
            (f.floor(size, 1), paint(rng), f.translation(x, -0.2, z) @ f.rotation("y", turn))
            for size, x, z, turn in ((1.9, -0.7, 0.1, 17), (1.3, 0.55, -0.35, 73), (2.3, 0.3, 0.6, 211))
        ]
        both_ways(tiles, f.Camera(f.look_at(eye, (0.1, -0.2, 0.05))), 64, 64)
    # A leaning plane through exactly representable points, reached by sheared, scaled, shifted meshes.
    lean = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0.5, 0.25, 1, -2.5], [0, 0, 0, 1]], dtype=float)
    steps = [
        np.eye(4),
        f.scaling(2, 2, 1),
        f.translation(0.25, -0.375, 0),
        f.translation(-0.5, 0.125, 0) @ f.scaling(0.5, 4, 1),
    ]
    leaning = [(patch(rng), paint(rng, 0.5 if k == 1 else None), lean @ step) for k, step in enumerate(steps)]
    leaning.append((f.quad(1.5, 1.25), paint(rng), lean))
    both_ways(leaning, camera, 64, 64)
    # The same shift computed by multiplication is rounded: no longer one plane, and every bit counts.
    placed = at(0, 0, 2) @ f.rotation("y", 41) @ f.rotation("x", -23)
    nearly = [
        (f.quad(1.6, 1.6), red, placed),
        (f.quad(1.2, 1.4), blue, placed @ f.translation(0.3, 0.1, 0)),
        (patch(rng), paint(rng), placed @ f.translation(-0.2, -0.3, 0)),
    ]
    both_ways(nearly, camera, 64, 64)

    # Planes a single step apart, facing and leaning; also a step that a sum in double precision loses.
    mesh = f.quad(1.5, 1.5)

    def raised(step):
        return f.Mesh(mesh.positions + np.array((0, 0, step)), mesh.triangles, mesh.uvs)

    for placed, step in itertools.product((at(0, 0, 2), lean), (2.0**-60, -(2.0**-60))):
        both_ways([(mesh, red, placed), (raised(step), blue, placed)], camera)
    # One unit in the last place of the depth, facing the camera and leaning.
    wide = f.quad(2.5, 2.5)
    deeper = f.translation(0, 0, np.nextafter(-3.5, -9.0))
    both_ways([(wide, red, at(0, 0, 3.5)), (wide, blue, deeper)], camera)
    lower = lean.copy()
    lower[2, 3] = np.nextafter(lean[2, 3], -3.0)
    both_ways([(mesh, red, lean), (mesh, blue, lower)], camera)

    # Faces that cross: equal exactly on a line of samples (columns, rows, a diagonal).
    def tilted(across, up, corners):
        return f.Mesh([(x, y, across * x + up * y - 2) for x, y in corners], [(0, 1, 2), (0, 2, 3)])

    one = [(-45 / 64, -37 / 64), (51 / 64, -41 / 64), (47 / 64, 39 / 64), (-43 / 64, 35 / 64)]
    other = [(-33 / 32, -23 / 32), (29 / 32, -27 / 32), (31 / 32, 21 / 32), (-25 / 32, 25 / 32)]
    for a, b in (
        ((0.5, 0), (-0.5, 0)),
        ((0, 0.25), (0, -0.5)),
        ((0.25, 0), (0, 0.25)),
        ((0.5, 0), (0.25, 0)),
    ):
        for first_material, second_material in ((red, blue), (red, glass)):
            both_ways(
                [(tilted(*a, one), first_material), (tilted(*b, other), second_material)],
                camera,
                65,
                49,
            )

    # The draw order, changed again and again, between objects in exactly the same place.
    placed = at(0.1, 0, 2) @ f.rotation("y", 35) @ f.rotation("x", 20)
    mesh = f.quad(2, 2)
    scene = f.Scene()
    same = [scene.add(mesh, f.Material(tuple(rng.uniform(0, 1, 4))), placed) for _ in range(4)]
    assert check(scene, f.Camera()).owner.max() == same[3].id
    scene.to_front(same[1])
    assert check(scene, f.Camera()).owner.max() == same[1].id
    scene.to_back(same[1])
    check(scene, f.Camera())
    scene.add(f.quad(1, 1), None, placed @ f.translation(0, 0, -0.3))
    scene.add(f.quad(1, 1), None, placed @ f.translation(0.4, 0, 0.3))
    check(scene, f.Camera())
    scene.remove(same[3])
    check(scene, f.Camera())
    # Within an object the higher triangle index is later.
    shades = rng.uniform(0, 1, (12, 4))
    thrice = f.Mesh(np.tile(mesh.positions, (3, 1)), [(0, 1, 2), (4, 5, 6), (8, 9, 10)], colors=shades)
    for material in (None, f.Material(mode="blend")):
        scene = f.Scene()
        scene.add(thrice, material, placed)
        check(scene, f.Camera())
    # Glass and solid surfaces at the same distance.
    kinds = [
        f.Material((1, 0, 0, 0.5), mode="blend"),
        f.Material((0, 1, 0, 1)),
        f.Material((0, 0, 1, 0.25), mode="blend"),
    ]
    for order in itertools.permutations(range(3)):
        scene = f.Scene((0.2, 0.4, 0.6))
        for i in order:
            scene.add(mesh, kinds[i], placed)
        check(scene, f.Camera())

    # Two parallel planes a few millionths apart, the farther one larger and first or last.
    cases = [(0.002, 1e7, 0.001), (1.0, 1e7, 0.001), (300.0, 1e7, 0.001), (4e5, 1e7, 0.1), (90.0, 100.0, 0.1)]
    for (w, far, near), turn, first_is_near in itertools.product(cases, (0, 40), (True, False)):
        scene = f.Scene()
        placed = f.translation(0, 0, -w) @ f.rotation("y", turn)
        small, large = f.quad(0.8 * w, 0.8 * w), f.quad(1.4 * w, 1.4 * w)
        parts = [
            (small, f.Material(), placed @ f.translation(0, 0, 4e-6 * w)),
            (large, f.Material((1, 0, 0, 1)), placed),
        ]
        for part in parts if first_is_near else parts[::-1]:
            scene.add(*part)
        check(scene, f.Camera(near=near, far=far), 48, 48, what="cdo")
    # Planes that meet in a line.
    for _ in range(6):
        scene = f.Scene()
        for k in range(4):
            turn = f.rotation("xyz"[k % 3], rng.uniform(-60, 60)) @ f.rotation(
                "yzx"[k % 3], rng.uniform(-60, 60)
            )
            scene.add(f.quad(2, 2), f.Material((k / 4, 1, 0, 1)), at(*rng.uniform(-0.2, 0.2, 2), 2) @ turn)
        check(scene, f.Camera(near=0.001, far=1e7), 48, 48, what="cdo")
    # Surfaces beyond far or in front of near are not there, sample by sample.
    scene = f.Scene((0, 0, 1))
    scene.add(f.quad(4, 4), None, at(0, 0, 2) @ f.rotation("y", 60))
    check(scene, f.Camera(near=1.5, far=2.5), 48, 48, what="cdo")


def test_04_coverage_and_sides():
    red = f.Material((1, 0, 0, 1))
    corners = {
        "corners on samples": [(-19.5, -10.5), (12.5, -10.5), (-3.5, 20.5)],
        "square angle": [(-8.5, -8.5), (7.5, -8.5), (-8.5, 7.5)],
        "other square angle": [(7.5, 7.5), (-8.5, 7.5), (7.5, -8.5)],
        "edges through samples": [(-20.5, 3.5), (4.5, -21.5), (11.5, 19.5)],
        "sliver": [(-30.5, -0.75), (30.5, -0.5), (30.5, -0.25)],
        "one sample": [(0.5, 0.25), (0.75, 0.75), (0.25, 0.75)],
        "no sample": [(0.75, 0.75), (1.25, 0.75), (1.0, 1.25)],
        "line": [(-10.5, -10.5), (0.5, 0.5), (10.5, 10.5)],
        "1/256 steps": [
            (-10 - 1 / 256, -9 + 3 / 256),
            (14 + 5 / 256, 2 - 7 / 256),
            (-3 + 1 / 128, 17 + 1 / 64),
        ],
    }
    for name, points in corners.items():
        seen = set()
        for order in itertools.permutations(range(3)):
            scene = f.Scene()
            scene.add(flat(points, [order]), red)
            seen.add(check(scene, PIXEL, what="do", least=1.0).owner.tobytes())
        assert len(seen) == 1, f"{name}: the order of the vertices matters"
    # The rectangle of samples between two pixels' centres holds its left column and its top row.
    scene = f.Scene()
    square = [(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)]
    scene.add(flat(square, [(0, 1, 2), (0, 3, 2)]), red)
    owner = f.Renderer(scene, PIXEL, 64, 64).render().owner
    expected = np.full((64, 64), -1)
    expected[29:34, 29:34] = 0
    assert (owner == expected).all()
    # Transforms that mirror do not change what is covered.
    scene = f.Scene()
    scene.add(flat([(x * -1, y) for x, y in square], [(0, 1, 2), (0, 3, 2)]), red, f.scaling(-1, 1, 1))
    assert (f.Renderer(scene, PIXEL, 64, 64).render().owner == expected).all()
    rng = np.random.default_rng(4)
    for _ in range(12):
        points = np.floor(rng.uniform(-40, 40, (30, 2)) * 2) / 2
        scene = f.Scene()
        scene.add(flat(points.tolist(), [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(10)]), red)
        check(scene, PIXEL, 80, 64, what="do", least=0.999)

    # A projected point exactly on the border between two steps of the grid goes up (2.2); one that is
    # short of it by any amount goes down. Each edge of this rectangle then lies on samples or beside them.
    def framed(change=lambda v, direction: v):
        half = 0.5 + 0.5 / 256  # a sample column or row, plus half a step
        left, right, top, bottom = -12 + half, 9 + half, -7 + half, 11 + half  # pixels from the centre
        xs = [change(left / 64, -1), change(right / 64, -1)]
        ys = [change(-top / 64, 1), change(-bottom / 64, 1)]  # up in eye space is down on the screen
        return [(xs[0], ys[0], -1), (xs[1], ys[0], -1), (xs[1], ys[1], -1), (xs[0], ys[1], -1)]

    def covered(points, transform=None, view=None):
        scene = f.Scene()
        scene.add(f.Mesh(points, [(0, 1, 2), (0, 2, 3)]), red, transform)
        camera = f.Camera(view, focal=2.0, near=0.5, far=100.0)
        owner = check(scene, camera, what="do", least=1.0).owner
        columns, rows = np.flatnonzero((owner == 0).any(axis=0)), np.flatnonzero((owner == 0).any(axis=1))
        return int(columns[0]), int(columns[-1]), int(rows[0]), int(rows[-1])

    on_the_border, short_of_it = (21, 41, 26, 43), (20, 40, 25, 42)
    assert covered(framed()) == on_the_border
    assert covered(framed(lambda v, d: np.nextafter(v, d * np.inf))) == short_of_it  # by one step of x
    assert covered(framed(lambda v, d: np.nextafter(v, -d * np.inf))) == on_the_border
    # Short of it by a part that a matrix product in double precision loses.
    small = 2.0**-70
    assert covered(framed(), f.translation(-small, small, 0)) == short_of_it
    assert covered(framed(), None, f.translation(-small, small, 0)) == short_of_it
    assert covered(framed(), f.translation(small, -small, 0)) == on_the_border
    lowered = [(x, y - 0.5, z) for x, y, z in framed()]  # exact
    assert covered(lowered, f.translation(0, 0.5, 0))[2:] == (26, 43)
    assert covered(lowered, f.translation(0, 0.5, 0), f.translation(0, small, 0))[2:] == (25, 42)
    # A third of the coordinate, tripled by the transform: the product is rounded back onto the border.
    tried = 0
    for column in range(-25, 25):
        edge = (column + 0.5 + 0.5 / 256) / 64
        third = edge / 3
        if 3.0 * third == edge and Fraction(third) * 3 != Fraction(edge):
            tried += 1
            points = [(third, 0.2, -1), (0.5 / 3, 0.2, -1), (0.5 / 3, -0.2, -1), (third, -0.2, -1)]
            left = column + 32 + (0 if Fraction(third) * 3 < Fraction(edge) else 1)
            assert covered(points, f.scaling(3, 1, 1))[0] == left
    assert tried >= 4, "the test itself is unsuitable"

    # Sides: a one-sided triangle is there only where the eye is in front of it (3.3).
    one_sided = f.Material((1, 0.5, 0, 1), double_sided=False)
    flips = {
        "none": f.identity(),
        "x": f.scaling(-1, 1, 1),
        "xy": f.scaling(-1, -2, 1),
        "xyz": f.scaling(-1, -1, -1),
        "z": f.scaling(1, 1, -1),
    }
    for (name, flip), turn in itertools.product(flips.items(), (0, 50, 180, 230)):
        scene = f.Scene()
        scene.add(f.quad(), one_sided, at(0, 0, 2) @ f.rotation("y", turn) @ flip)
        frame = check(scene, f.Camera())
        facing = (turn in (0, 50)) != ("z" in name)
        assert (frame.owner == 0).any() == facing, f"mirrored {name}, turned {turn}"
        # A view that mirrors.
        check(scene, f.Camera(f.scaling(-1, 1, 1)))
    # Boxes seen from outside and inside, solid and glass.
    rng = np.random.default_rng(11)
    for flip, w in itertools.product(flips.values(), (2.0, 0.1)):
        scene = f.Scene((0.5, 0.5, 0.5))
        placed = at(0, 0, w) @ f.rotation("x", 25) @ f.rotation("y", 30) @ flip
        scene.add(colored(rng, f.box()), f.Material(double_sided=False), placed)
        scene.add(colored(rng, f.box(1.2, 1.2, 1.2)), f.Material(mode="blend", double_sided=False), placed)
        check(scene, f.Camera(near=0.05))


def test_05_near_cut_and_far_points():
    rng = np.random.default_rng(5)
    # Vertices beside and behind the eye.
    for turn in range(0, 360, 45):
        scene = f.Scene((0, 0, 0.5))
        scene.add(colored(rng, f.floor(6, 1)), None, f.translation(0.2, -0.3, 0))
        wall = f.translation(0.9, 0, 0.1) @ f.rotation("y", -80)
        scene.add(colored(rng, f.quad(5, 1)), None, wall)
        check(scene, f.Camera(f.rotation("y", turn + 7), near=0.2))
    # Triangles whose points lie very far outside the image, but whose edges cross it.
    for near, size in ((0.5, 900.0), (0.01, 30000.0), (0.001, 700000.0)):
        for turn in (0.0, 33.0, 101.0, 215.0):
            scene = f.Scene((0, 0, 0.5))
            reach = [(-size, 0.05, -1.3), (size, 0.11, -1.1), (size / 3, -size, -1.6)]
            scene.add(f.Mesh(reach, [(0, 1, 2)]), None, f.rotation("z", turn))
            check(scene, f.Camera(near=near, far=1e7), what="cdo", least=0.99)
            scene.add(
                f.floor(size, 1), f.Material((0, 1, 0, 1)), f.rotation("z", turn) @ f.translation(0, -0.2, 0)
            )
            check(scene, f.Camera(near=near, far=1e7), what="cdo", least=0.9)
    # The cut edge is snapped onto the samples of a column, whose own distance is just below near.
    near = 32 / (16.5 - 1 / 1024)
    scene = f.Scene((0, 0, 0.5))
    wall = [(-0.5, -9, -1), (-0.5, -9, -9), (-0.5, 9, -9), (-0.5, 9, -1)]
    scene.add(f.Mesh(wall, [(0, 1, 2), (0, 2, 3)]))
    frame = check(scene, f.Camera(focal=2.0, near=near), what="cdo", least=0.98)
    assert (frame.owner[:, 15] == -1).all() and (frame.owner[:, 16] == 0).all()
    # The front of a triangle stays its front when it is cut.
    for order in ((0, 1, 2), (1, 2, 0), (2, 1, 0), (1, 0, 2)):
        scene = f.Scene()
        mesh = f.Mesh([(0, 1, 3), (-2, -1, -3), (2, -1, -3)], [order])
        scene.add(mesh, f.Material(double_sided=False))
        check(scene, f.Camera(near=0.4))
    # Leaning planes whose distance is exactly near or far at whole lines of samples (3.2). With
    # focal 2 and height 64 the ray through pixel (i, j) has x = (2i + 1 - 64) / 128 and y likewise.
    corners = [(-77 / 64, -69 / 64), (83 / 64, -71 / 64), (79 / 64, 73 / 64), (-67 / 64, 65 / 64)]
    steps = (np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0))
    for across, up, column, row in ((1, 0, 40, 30), (-1, 0, 44, 30), (0, 1, 30, 40), (0.5, 0.25, 37, 22),
                                    (-0.5, 0.75, 25, 41), (0.25, -1, 44, 35)):  # fmt: skip
        ray = ((2 * column + 1 - 64) / 128, (64 - 2 * row - 1) / 128)
        base = 1 + across * ray[0] + up * ray[1]  # so the distance at this sample is exactly 1
        points = [(x, y, across * x + up * y - base) for x, y in corners]
        for triangles in ([(0, 1, 2), (0, 2, 3)], [(1, 2, 3), (1, 3, 0)]):
            scene = f.Scene((0, 0, 0.5))
            scene.add(f.Mesh(points, triangles))
            for limit, keyword in itertools.product(steps, ("near", "far")):
                camera = f.Camera(focal=2.0, **{keyword: limit})
                distance = check(scene, camera, what="do", least=1.0).distance[row, column]
                if keyword == "far":  # nothing is cut at far: the sample is inside the sheet
                    assert np.isfinite(distance) == (limit >= 1), f"far = {limit!r}: {distance!r}"
                elif (across, up) == (-1, 0):
                    # The cut runs through the samples of this column and is the left edge of what
                    # is left, so they stay covered (2.3); 3.2 decides by the distance itself.
                    assert np.isfinite(distance) == (limit <= 1), f"near = {limit!r}: {distance!r}"


def sheet(rng, across, down, wobble):
    """A grid of jittered triangles; every triangle has its own vertices, in any order."""
    x, y = np.meshgrid(np.linspace(-1, 1, across + 1), np.linspace(-1, 1, down + 1))
    grid = np.stack([x, y, np.zeros_like(x)], axis=2)
    grid[1:-1, 1:-1] += rng.uniform(-1, 1, (down - 1, across - 1, 3)) * (wobble / across, wobble / down, 0)
    positions, triangles = [], []
    for r, c in itertools.product(range(down), range(across)):
        a, b, d, e = grid[r, c], grid[r, c + 1], grid[r + 1, c + 1], grid[r + 1, c]
        halves = [(a, b, d), (a, d, e)] if rng.random() < 0.5 else [(a, b, e), (b, d, e)]
        for half in halves:
            order = rng.permutation(3)
            triangles.append(tuple(len(positions) + i for i in range(3)))
            positions += [half[i] for i in order]
    return f.Mesh(positions, triangles)


def test_06_shared_edges():
    rng = np.random.default_rng(6)
    glass = f.Material((1, 1, 1, 0.5), mode="blend")
    views = [
        (f.scaling(3, 3, 1), 1.1, 0.1),  # seen from the front, larger than the image
        (f.rotation("x", -80) @ f.scaling(2, 2, 1), 1.5, 0.1),
        (
            f.translation(0, -0.5, 0) @ f.rotation("x", -85) @ f.scaling(9, 9, 1),
            0.9,
            0.35,
        ),  # passes the eye, cut
        (f.translation(1, 0, 0) @ f.rotation("y", 85) @ f.scaling(7, 40, 1), 0.7, 0.5),
        (f.rotation("y", 78) @ f.scaling(4000, 9000, 1), 60.0, 0.01),
    ]
    for placed, w, near in views:
        for _ in range(3):
            mesh = sheet(rng, 9, 8, 0.6)
            scene = f.Scene((0, 0, 0))
            scene.add(mesh, glass, f.translation(0.07, -0.05, -w) @ placed)
            camera = f.Camera(near=near, far=1e6)
            image = f.Renderer(scene, camera, 96, 64).render().color[:, :, 0]
            twice = np.abs(image - 0.75) < 1e-6
            assert not twice.any(), f"{twice.sum()} samples are covered twice"
            # The same surface in one piece has the same outline up to snapping, so look inside only.
            whole = f.Scene((0, 0, 0))
            whole.add(f.quad(2, 2), glass, f.translation(0.07, -0.05, -w) @ placed)
            inside = model.render(whole, camera, 96, 64).color[:, :, 0] > 0.4
            for axis, step in itertools.product((0, 1), (-1, 1)):
                inside &= np.roll(inside, step, axis)
            holes = inside[1:-1, 1:-1] & (image[1:-1, 1:-1] < 0.4)
            assert not holes.any(), f"{holes.sum()} samples are left out"
            assert inside.sum() > 200, "the test itself is unsuitable"

    # Edges that run exactly through samples, between triangles of either orientation.
    for _ in range(6):
        mesh = sheet(rng, 8, 8, 0)
        points = {tuple(p) for p in mesh.positions.tolist()}
        moved = {p: p for p in points}
        for x, y, z in points:
            if max(abs(x), abs(y)) < 1:  # by up to 3 of the 8 pixels between two points, in half pixels
                dx, dy = (rng.integers(-5, 6, 2) / 64).tolist()
                moved[(x, y, z)] = (x + dx, y + dy, z)
        scene = f.Scene((0, 0, 0))
        placed = f.translation(1 / 128, 1 / 128, -1) @ f.scaling(0.5, 0.5, 1)
        scene.add(f.Mesh([moved[tuple(p)] for p in mesh.positions.tolist()], mesh.triangles), glass, placed)
        image = f.Renderer(scene, PIXEL, 80, 80).render().color[:, :, 0]
        assert (np.abs(image[9:71, 9:71] - 0.5) < 1e-6).all(), "samples on shared edges are not covered once"


def leaves(rng, size=8, wrap="repeat"):
    pixels = rng.uniform(0, 1, (size, size, 4))
    pixels[:, :, 3] = rng.integers(0, 2, (size, size))
    return f.Texture(pixels, wrap)


def counted(rng, width=16, height=16, wrap="repeat", alpha=None):
    """A texture that counts its lookups; ``alpha`` None for random holes."""
    pixels = rng.uniform(0, 1, (height, width, 4))
    pixels[:, :, 3] = rng.integers(0, 2, (height, width)) if alpha is None else alpha
    return Counted(pixels, wrap)


def lookups(scene, camera, textures, width=64, height=64, note=""):
    """A new renderer's first frame: correct, and no more lookups than 7.5 allows. Returns the latter."""
    expected = model.render(scene, camera, width, height)
    assert expected.certain.mean() >= 0.97, "the test itself is unsuitable"
    assert not expected.open.any() and not model.tight(expected).any(), "the test itself is unsuitable"
    for texture in textures:
        texture.count = 0
    frame = f.Renderer(scene, camera, width, height, 16).render()
    compare(frame, expected)
    allowed = model.lookups_allowed(None, expected, {})
    result = [allowed.get(id(texture), 0) for texture in textures]
    for k, (texture, most) in enumerate(zip(textures, result, strict=True)):
        assert texture.count <= most, f"{note}: texture {k} looked up {texture.count} times, needed {most}"
    return result


class Painted(Counted):
    """Returns ``shows``, a colour or a function of the arguments, whatever its pixels are (4.5)."""

    def __init__(self, pixels, shows):
        super().__init__(pixels)
        self.shows = shows

    def lookup(self, u, v, footprint):
        super().lookup(u, v, footprint)
        if callable(self.shows):
            return self.shows(u, v, footprint)
        return np.tile(np.array(self.shows, dtype=float), (len(u), 1))


def waves(u, v, footprint):
    """A colour that tells a wrapped coordinate or a limited footprint from the real one."""
    u, v, footprint = (np.asarray(a, dtype=float) for a in (u, v, footprint))
    part = footprint / (1 + footprint)
    return np.stack(
        [0.5 + 0.5 * np.sin(1.7 * u), 0.5 + 0.5 * np.sin(2.3 * v), part, 0.6 + 0.3 * np.sin(3 * u)], axis=1
    )


def test_07_lookups_needed():
    rng = np.random.default_rng(7)
    camera = f.Camera()

    def build(parts):
        """``parts``: (mesh, mode, transform, base index or None, options), each with its own texture."""
        scene, textures, objects = f.Scene((0.2, 0.3, 0.4)), [], []
        for mesh, mode, transform, on, options in parts:
            alpha = options.pop("alpha", None if mode == "cutout" else 0.6)
            textures.append(counted(rng, alpha=alpha))
            material = f.Material(texture=textures[-1], mode=mode, **options)
            objects.append(scene.add(mesh, material, transform, on=None if on is None else objects[on]))
        return scene, textures, objects

    turned = at(0, 0, 2) @ f.rotation("y", 25)
    big, mid, small = f.quad(2.4, 2.4), f.quad(1.6, 1.6), f.quad(0.8, 0.8)

    # Opaque surfaces behind others, drawn before and after them.
    parts = [
        (big, "opaque", at(0, 0, 3), None, {}),
        (small, "opaque", at(0.1, 0, 2.5), None, {}),  # behind the next one
        (mid, "opaque", at(0, 0, 2), None, {}),
        (mid, "opaque", turned @ f.translation(0.4, 0.3, 0), None, {}),
    ]
    for order in (parts, parts[::-1]):
        scene, textures, _ = build([(m, k, t, on, dict(o)) for m, k, t, on, o in order])
        assert 0 in lookups(scene, camera, textures, note="opaque"), "the test itself is unsuitable"

    # Cutouts: from the front to the first one that passes, none behind what is opaque.
    parts = [
        (mid, "cutout", at(0, 0, 1.8), None, {}),
        (mid, "cutout", at(0.1, 0, 2.0) @ f.rotation("y", 50), None, {}),
        (mid, "cutout", at(0.1, 0, 2.0) @ f.rotation("y", -50), None, {}),
        (mid, "opaque", at(-0.2, 0, 2.4), None, {}),
        (mid, "cutout", at(0, 0, 2.8), None, {}),
        (big, "cutout", at(0, 0, 3.0), None, {}),
    ]
    for order in (parts, parts[::-1], [parts[k] for k in (3, 5, 0, 4, 2, 1)]):
        scene, textures, _ = build([(m, k, t, on, dict(o)) for m, k, t, on, o in order])
        lookups(scene, camera, textures, note="cutouts")

    # Decals in layers: only "opaque" and "cutout" ones replace, also a "blend" one with alpha 1 does not.
    parts = [
        (big, "opaque", turned, None, {}),
        (mid, "blend", turned, 0, {"alpha": 1.0}),
        (small, "opaque", turned @ f.translation(-0.3, 0, 0), 0, {}),
        (mid, "cutout", turned @ f.translation(0.3, 0.2, 0.1), 0, {}),
        (small, "blend", turned @ f.translation(0.1, -0.2, -0.1), 0, {}),
        (small, "cutout", turned @ f.translation(0.5, -0.4, 0), 0, {}),
        (small, "opaque", turned @ f.translation(0.5, 0.4, 0), 0, {}),
    ]
    scene, textures, objects = build(parts)
    lookups(scene, camera, textures, note="decals")
    scene.to_back(objects[6])  # now the earliest decal
    lookups(scene, camera, textures, note="decals, reordered")
    objects[0].material = f.Material(texture=textures[0], mode="cutout")
    lookups(scene, camera, textures, note="decals on a cutout")

    # Exactly equal distances: patches of one wall; only what is shown counts, the latest.
    for _ in range(3):
        placed = at(0, 0, 2.2) @ f.rotation("y", 33) @ f.rotation("x", 14)
        meshes = [patch(rng) for _ in range(4)]
        modes = ["opaque", "cutout", "blend", "cutout", "opaque"]
        parts = [(meshes[k % 4], mode, placed, None, {}) for k, mode in enumerate(modes)]
        parts.append((f.quad(1.5, 1.5), "opaque", placed, None, {}))
        order = rng.permutation(len(parts))
        scene, textures, _ = build([(*parts[k][:4], dict(parts[k][4])) for k in order])
        lookups(scene, camera, textures, note="one plane")

    # Glass: nothing behind a solid surface; alpha 0 or 1 makes no difference.
    parts = [
        (mid, "opaque", at(0, 0, 2), None, {}),
        (big, "blend", at(0, 0, 2.6), None, {}),  # behind the wall
        (mid, "blend", at(0.3, 0, 1.8), None, {"alpha": 0.0}),
        (mid, "blend", at(-0.3, 0, 1.7), None, {"alpha": 1.0}),
        (small, "blend", at(-0.3, 0, 1.9), None, {}),
        (f.box(0.5, 0.5, 0.5), "blend", turned, None, {}),
    ]
    scene, textures, _ = build(parts)
    needed = lookups(scene, camera, textures, note="glass")
    assert needed[2] > 0 and needed[4] > 0, "the test itself is unsuitable"

    # What cannot be seen: hidden, seen from behind, beyond near or far, on a base that shows no decals.
    parts = [
        (mid, "opaque", at(0, 0, 2) @ f.rotation("y", 180), None, {"double_sided": False}),
        (mid, "opaque", at(0, 0, 9), None, {}),
        (small, "opaque", at(0, 0, 0.3), None, {}),
        (big, "cutout", at(0, 0, 3) @ f.rotation("y", 65), None, {}),  # partly beyond far
        (mid, "opaque", at(0, 0, 2.2), None, {}),
        (small, "opaque", at(0.6, 0.6, 2.0), None, {}),
        (small, "blend", at(-0.6, 0.6, 2.0), None, {}),
        (small, "opaque", at(0.6, 0.6, 2.0), 5, {}),
        (small, "opaque", at(-0.6, 0.6, 2.0), 6, {}),
        (mid, "opaque", at(0, 0, 2.2), 1, {}),
        (f.box(), "opaque", at(0, -0.5, 2.6), None, {"double_sided": False}),
    ]
    scene, textures, objects = build(parts)
    objects[5].visible = False
    needed = lookups(scene, f.Camera(near=0.5, far=3.5), textures, note="unseen")
    assert [needed[k] for k in (0, 1, 2, 5, 7, 8, 9)] == [0] * 7, "the test itself is unsuitable"

    # Two objects in one place show the same values (7.6).
    shared = counted(rng, alpha=0.6)
    scene = f.Scene()
    scene.add(mid, f.Material(texture=shared, mode="blend"), at(0.013, 0.007, 2.03))
    scene.add(mid, f.Material(texture=shared, mode="blend"), at(0.013, 0.007, 2.03))
    scene.add(big, f.Material(texture=shared), at(-0.009, 0.011, 2.4))
    lookups(scene, camera, [shared], note="shared")

    # Nor do equal values elsewhere: other triangles, objects, distances and samples (7.6).
    lean = at(0.013, 0.007, 2.03) @ f.rotation("y", 31) @ f.rotation("x", -17)
    points, uvs = mid.positions, mid.uvs
    other_cut = f.Mesh(points, [(0, 1, 3), (1, 2, 3)], uvs)
    fan = f.Mesh(
        [*points, (0.3, 0.1, 0.0)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], [*uvs, (0.6875, 0.4375)]
    )
    flipped = f.Mesh(points, [(2, 1, 0), (3, 2, 0)], uvs)
    part = f.Mesh(np.asarray(points) / 2, mid.triangles, np.asarray(uvs) / 2 + 0.25)
    one_value = f.Mesh(points, mid.triangles, [(0.3, 0.7)] * 4)
    columns = f.Mesh(points, mid.triangles, [(0.0, 0.3), (1.0, 0.3), (1.0, 0.3), (0.0, 0.3)])
    facing, wide = at(0, 0, 2), f.scaling(2, 2, 2)
    for note, parts in {
        "another diagonal": [(mid, lean), (other_cut, lean)],
        "seen from behind": [(mid, lean), (flipped, lean)],
        "a part of it": [(mid, lean), (part, lean), (part, lean)],
        "twice as far and as large": [(mid, lean), (other_cut, wide @ lean)],
        "one value": [(one_value, lean), (one_value, facing)],
        "one value in each column": [(columns, facing)],
        "beside each other": [(mid, at(-0.5, 0, 2)), (mid, at(0.5, 0, 2)), (mid, at(0.125, 0.25, 2))],
    }.items():
        shared = Painted(rng.uniform(0, 1, (16, 8, 4)), waves)
        scene = f.Scene((0.2, 0.3, 0.4))
        for mesh, placed in parts:
            scene.add(mesh, f.Material((1, 1, 1, 0.6), shared, "blend"), placed)
        lookups(scene, camera, [shared], note=note)
        # The same, where what is needed of the second hides part of the first.
        scene.add(small, f.Material((1, 0, 0, 1)), at(0.2, 0.1, 1.5))
        lookups(scene, camera, [shared], note=note + ", partly hidden")

    # The frame shows what lookup returns (4.5).
    for shows in ((0.25, 0.5, 0.75, 1.0), (0.9, 0.2, 0.4, 0.3), waves):
        pixels = rng.uniform(0, 1, (8, 8, 4))
        painted = [Painted(pixels, shows) for _ in range(4)]
        scene = f.Scene((0.2, 0.3, 0.4))
        wall = scene.add(f.quad(2.4, 2.4, 3.5), f.Material(texture=painted[0]), turned)
        scene.add(small, f.Material(texture=painted[1]), turned, on=wall)
        scene.add(f.quad(1.6, 1.6, 40), f.Material(texture=painted[2], mode="cutout"), at(0.4, 0.2, 1.8))
        scene.add(mid, f.Material(texture=painted[3], mode="blend"), at(-0.4, -0.2, 1.6))
        lookups(scene, camera, painted, note="what lookup returns")

    # What lookup returns (4.2, 4.3).
    for (width, height), wrap in itertools.product(
        ((16, 16), (64, 4), (1, 32), (256, 2), (1, 1)), ("repeat", "clamp")
    ):
        texture = noise(rng, width, height, wrap)
        u, v = rng.uniform(-3, 3, (2, 500))
        u[:50], v[:50] = rng.uniform(-10_000, 10_000, (2, 50))
        footprint = 2.0 ** rng.uniform(-3, 11, 500)
        footprint[50:70] = 2.0 ** rng.integers(0, 10, 20)
        footprint[70:75] = (0.0, 1.0, 0.5, 1e9, 2.0)
        result = texture.lookup(u, v, footprint)
        assert result.shape == (500, 4)
        wrong = np.abs(result - model.lookup(texture, u, v, footprint)).max(axis=1) > 1.01e-5
        assert not wrong.any(), f"lookup is wrong at {wrong.sum()} elements of {(width, height, wrap)}"


def test_08_cutouts():
    rng = np.random.default_rng(8)
    for cutoff, back_first in itertools.product((0.3, 0.7), (True, False)):
        leaf = f.Material(texture=leaves(rng), mode="cutout", cutoff=cutoff)
        parts = [
            (f.quad(3, 3), f.Material((0.1, 0.5, 0.9, 0.0)), at(0, 0, 3)),
            (f.quad(2, 2), leaf, at(0, 0, 2) @ f.rotation("y", 50)),
            (f.quad(2, 2), leaf, at(0, 0, 2) @ f.rotation("y", -50)),
            (f.quad(1, 1), f.Material((1, 0, 0, 0.4), mode="blend"), at(0, 0, 2.6)),
        ]
        scene = f.Scene((0.5, 0.5, 0.5))
        for part in parts if back_first else parts[::-1]:
            scene.add(*part)
        frame = check(scene, f.Camera())
        assert len(np.unique(frame.owner)) >= 4
    # Behind the holes there is only the background, and it has no distance.
    scene = f.Scene((0.5, 0.5, 0.5))
    scene.add(f.quad(3, 3), f.Material(texture=leaves(rng), mode="cutout"), at(0, 0, 1.5))
    frame = check(scene, f.Camera())
    assert (frame.owner == -1).any() and np.isinf(frame.distance[frame.owner == -1]).all()
    # The alpha that counts is the product of 4.4, not only that of the texture.
    scene.objects[0].material = f.Material((1, 1, 1, 0.9), leaves(rng), "cutout", 0.45)
    check(scene, f.Camera())
    scene = f.Scene((0.5, 0.5, 0.5))
    fading = f.Mesh(f.quad().positions, f.quad().triangles, colors=rng.uniform(0, 1, (4, 4)))
    scene.add(fading, f.Material(mode="cutout"), at(0, 0, 1.6) @ f.rotation("x", 60))
    check(scene, f.Camera())
    # A box of leaves: the far sides are seen through the holes of the near ones.
    scene = f.Scene((0.5, 0.5, 0.5))
    texture = leaves(rng, 4)
    scene.add(
        f.box(),
        f.Material(texture=texture, mode="cutout"),
        at(0, 0, 2) @ f.rotation("y", 30) @ f.rotation("x", 25),
    )
    scene.add(f.box(0.5, 0.5, 0.5), f.Material(texture=texture), at(0, 0, 2))
    check(scene, f.Camera())


def test_09_glass():
    rng = np.random.default_rng(9)

    def pane():
        return f.Material((*rng.uniform(0, 1, 3).tolist(), float(rng.uniform(0.2, 0.8))), mode="blend")

    # Panes that go through each other: the order changes within a triangle.
    for _ in range(4):
        scene = f.Scene((1, 1, 1))
        for k in range(4):
            scene.add(
                f.quad(2.5, 2.5), pane(), at(0, 0, 2) @ f.rotation("y", 45 * k + 10) @ f.rotation("x", 5 * k)
            )
        scene.add(f.box(0.6, 0.6, 0.6), f.Material((0, 0.5, 0, 1)), at(0.2, 0.1, 2.1))
        check(scene, f.Camera())
    # A long pane whose middle is nearer or farther than a small one's.
    for w in (1.2, 2.0, 4.0):
        for swap in (False, True):
            scene = f.Scene((1, 1, 1))
            long = (f.quad(12, 1), pane(), at(0, 0, 3) @ f.rotation("y", 75))
            small = (f.quad(0.8, 0.8), pane(), at(0, 0, w))
            for part in (small, long) if swap else (long, small):
                scene.add(*part)
            check(scene, f.Camera())
    # The triangles of one mesh, both sides of a box, with vertex alpha and a texture.
    scene = f.Scene((1, 1, 1))
    texture = noise(rng, 16, 16)
    scene.add(
        colored(rng, f.box()),
        f.Material(texture=texture, mode="blend"),
        at(0, 0, 2) @ f.rotation("y", 40) @ f.rotation("x", 30),
    )
    scene.add(colored(rng, f.box()), f.Material(mode="blend"), at(0.3, 0.2, 2.2) @ f.rotation("y", 10))
    frame = check(scene, f.Camera())
    assert (frame.owner == -1).all() and np.isinf(frame.distance).all()
    # Very close to each other.
    for order in ((0, 1), (1, 0)):
        scene = f.Scene((1, 1, 1))
        for k in order:
            scene.add(
                f.quad(1 + k, 1 + k), pane(), at(0, 0, 0.05 * (1 + 1e-5 * k)) @ f.scaling(0.05, 0.05, 0.05)
            )
        check(scene, f.Camera(near=0.01, far=1e6))


def test_10_decals():
    rng = np.random.default_rng(10)
    camera = f.Camera()
    red, half = f.Material((1, 0, 0, 1)), f.Material((0, 0, 1, 0.4), mode="blend")
    turned = at(0, 0, 2) @ f.rotation("y", 40)
    # On the surface, floating in front of it and lying behind it: its own distance has no meaning.
    for shift in (0.0, 1e-3, 0.4, -1e-3, -0.4):
        scene = f.Scene((0.5, 0.5, 0.5))
        wall = scene.add(f.quad(2, 2), None, turned)
        scene.add(f.quad(1, 1), red, turned @ f.translation(0, 0, shift), on=wall)
        frame = check(scene, camera)
        assert np.allclose(frame.color[32, 32], (1, 0, 0), rtol=0, atol=1e-5) and set(
            np.unique(frame.owner)
        ) == {-1, wall.id}
    # Only on its object, not on another one at almost the same or at the same distance.
    for shift in (1e-5, 0.02, -0.02):
        scene = f.Scene((0.5, 0.5, 0.5))
        wall = scene.add(f.quad(2, 2), None, turned)
        scene.add(f.quad(1, 0.7), f.Material((0, 1, 0, 1)), turned @ f.translation(0.3, 0, shift))
        scene.add(f.quad(1, 1), red, turned, on=wall)
        check(scene, camera)
    # Order among decals, glass in front, modes.
    scene = f.Scene((0.5, 0.5, 0.5))
    wall = scene.add(f.quad(2, 2), f.Material(texture=leaves(rng), mode="cutout"), turned)
    first_one = scene.add(f.quad(1.5, 0.6), half, turned @ f.translation(0, 0, 0.1), on=wall)
    scene.add(f.quad(0.6, 1.5), f.Material(texture=leaves(rng), mode="cutout"), turned, on=wall)
    scene.add(f.quad(3, 0.3), f.Material((1, 1, 0, 0.5), mode="blend"), turned @ f.translation(0, 0, 0.05))
    scene.add(f.quad(1, 1), red, at(0.4, 0.4, 2.0))
    check(scene, camera)
    scene.to_front(first_one)
    check(scene, camera)
    scene.to_back(first_one)  # before its own base
    check(scene, camera)
    # The two triangles of a decal over each other, and sides.
    folded = f.Mesh([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2), (0, 1, 3)])
    scene.add(folded, half, turned, on=wall)
    scene.add(
        f.quad(1, 1), f.Material((0, 1, 1, 1), double_sided=False), turned @ f.rotation("y", 180), on=wall
    )
    check(scene, camera)
    # A base that is hidden, made of glass or removed shows no decals.
    for change in ("visible", "glass", "removed", "decal"):
        scene = f.Scene((0.5, 0.5, 0.5))
        behind = scene.add(f.quad(3, 3), f.Material((0, 1, 0, 1)), at(0, 0, 2.0001))
        wall = scene.add(f.quad(2, 2), None, at(0, 0, 2))
        scene.add(f.quad(1, 1), red, at(0, 0, 2), on=wall)
        check(scene, camera)
        if change == "visible":
            wall.visible = False
        elif change == "glass":
            wall.material = half
        elif change == "removed":
            scene.remove(wall)
        else:
            wall.on = behind
        check(scene, camera)


class Watch:
    """A renderer whose frames are checked against 6.1, 6.2 and 7.2 one after the other.

    With ``textures`` (of the class ``Counted``) its lookups are checked against 7.5 and 7.6 as well. With
    ``margin`` no sample may be one where rounding decides an alpha test, a texel or a level (1.6).
    """

    def __init__(self, scene, camera, width=96, height=64, tile=16, textures=(), margin=False):
        self.renderer = f.Renderer(scene, camera, width, height, tile)
        self.scene, self.size, self.textures = scene, (width, height, tile), textures
        self.margin = margin
        self.last = self.kept = self.shown = None
        self.written = {}

    def step(self, note=""):
        width, height, tile = self.size
        camera = self.renderer.camera
        now = model.snapshot(self.scene, camera, width, height, tile)
        expected = model.render(self.scene, camera, width, height)
        if self.textures:
            # Counted as allowed where rounding decides (1.6); hardly any sample may be like that.
            unsure = int((model.tight(expected) | expected.open).sum())
            most = 0 if self.margin else 20 + expected.owner.size // 100
            assert unsure <= most, f"{note}: the test itself is unsuitable"
        for texture in self.textures:
            texture.count = 0
        frame = self.renderer.render()
        compare(frame, expected)
        if self.textures:
            writes = {id(t): t.log[self.written.get(id(t), 0) :] for t in self.textures}
            self.needed = model.lookups_allowed(None, expected, {})
            self.allowed = model.lookups_allowed(self.shown, expected, writes)  # last: it sets ``kept``
            for k, texture in enumerate(self.textures):
                most = self.allowed.get(id(texture), 0)
                assert (
                    texture.count <= most
                ), f"{note}: texture {k} looked up {texture.count} times, at most {most}"
            self.shown = expected
            self.written = {id(t): len(t.log) for t in self.textures}
        everything = [
            (x, y, min(tile, width - x), min(tile, height - y))
            for y in range(0, height, tile)
            for x in range(0, width, tile)
        ]
        listed = [tuple(t) for t in frame.tiles]
        assert listed == [t for t in everything if t in listed], f"{note}: tiles out of order or not tiles"
        if self.last is None:
            assert listed == everything
        else:
            extra = set(listed) - set(model.tiles_allowed(self.last, now, width, height, tile))
            assert not extra, f"{note}: {sorted(extra)} listed, but their entries are the same"
            outside = np.ones((height, width), dtype=bool)
            for x, y, w, h in listed:
                outside[y : y + h, x : x + w] = False
            for name, old in self.kept.items():
                same = getattr(frame, name)[outside] == old[outside]
                assert same.all(), f"{note}: {name} changed outside the listed tiles"
        self.last = now
        self.kept = {name: getattr(frame, name).copy() for name in ("color", "distance", "owner")}
        return frame


def test_11_lookups_reused():
    rng = np.random.default_rng(11)
    view = f.look_at((0, 1.6, 4), (0, 0.5, 0))
    camera = f.Camera(view)
    textures = {
        "ground": counted(rng, 64, 64, alpha=1.0),
        "wall": counted(rng, 8, 8, "clamp", alpha=1.0),
        "tree": counted(rng, 16, 8),
        "pane": counted(rng, 4, 32, alpha=0.5),
        "mark": counted(rng, 32, 2, "clamp", alpha=0.7),
        "blocks": counted(rng, 16, 16, alpha=1.0),  # two objects use it
        "spare": counted(rng, 8, 8, alpha=1.0),
    }
    every = list(textures.values())
    scene = f.Scene((0.2, 0.3, 0.4))

    def add(name, mesh, transform, mode="opaque", on=None):
        return scene.add(mesh, f.Material(texture=textures[name], mode=mode), transform, on=on)

    ground = add("ground", f.floor(8, 3), f.identity())
    wall = add("wall", f.quad(2.2, 1.6), f.translation(-0.4, 0.8, -0.8) @ f.rotation("y", 20))
    tree = add("tree", f.quad(1.1, 1.3), f.translation(0.4, 0.66, 0), "cutout")
    pane = add("pane", f.quad(0.9, 0.9), f.translation(-0.7, 0.5, 0.6), "blend")
    mark = add("mark", f.quad(1.0, 0.5), wall.transform @ f.translation(0.2, 0.1, 0), "blend", on=wall)
    add("blocks", f.box(0.5, 0.5, 0.5), f.translation(1.3, 0.25, -0.2))
    add("blocks", f.box(0.4, 0.4, 0.4), f.translation(-1.5, 0.2, 0.4) @ f.rotation("y", 30))
    mover = scene.add(f.box(0.3, 0.3, 0.3), f.Material((1, 0, 0, 1)), f.translation(-1.8, 0.4, 1.4))
    a = Watch(scene, camera, 96, 72, 16, every, margin=True)
    b = Watch(scene, camera, 64, 64, 24, every, margin=True)

    def total(watch):
        return sum(watch.allowed.values())

    a.step("first")
    b.step("the other renderer")
    a.step("nothing")
    assert total(a) == 0

    def step(note, *edits, none=False):
        for edit in edits:
            edit()
        a.step(note)
        if none:
            assert total(a) == 0, "the test itself is unsuitable"

    def material(obj, **changes):
        return lambda: setattr(obj, "material", replace(obj.material, **changes))

    def place(obj, transform):
        return lambda: setattr(obj, "transform", transform)

    def show(obj, visible):
        return lambda: setattr(obj, "visible", visible)

    # What never is a reason to look a value up again.
    step(
        "colour", material(wall, color=(0.5, 1.0, 0.7, 1.0)), material(mark, color=(1, 1, 1, 0.3)), none=True
    )
    step("an equal material", material(ground), none=True)
    step("background", lambda: setattr(scene, "background", (0.9, 0.8, 0.1)), none=True)
    step("order", lambda: scene.to_front(ground), lambda: scene.to_back(pane), none=True)
    step("sides", material(wall, double_sided=False), none=True)
    step("opaque as a cutout without holes", material(wall, mode="cutout"), none=True)
    step("and opaque again", material(wall, mode="opaque"), none=True)
    step("glass made solid", material(pane, mode="opaque"), none=True)
    step("and glass again", material(pane, mode="blend"))
    step("cutoff higher", material(tree, cutoff=1.0, color=(1, 1, 1, 0.8)))
    assert a.allowed[id(textures["tree"])] == 0
    step("cutoff lower", material(tree, cutoff=0.5))
    assert a.allowed[id(textures["tree"])] == 0
    step("decal off its base", lambda: setattr(mark, "on", None))
    step("decal back", lambda: setattr(mark, "on", wall))
    step("another object moves", place(mover, f.translation(-1.7, 0.4, 1.4)))
    for k in range(6):
        step(f"it crosses the ground, {k}", place(mover, f.translation(-1.4 + 0.5 * k, 0.4, 1.4 - 0.1 * k)))
    step("add and remove", lambda: scene.remove(scene.add(f.box(2, 2, 2))), none=True)
    # Only the state at the two calls counts.
    old = wall.transform
    step("moved and moved back", place(wall, f.translation(0, 1, -1)), place(wall, old), none=True)
    step("hidden and shown", show(tree, False), show(tree, True), none=True)
    step(
        "another texture and back",
        material(wall, texture=textures["spare"]),
        material(wall, texture=textures["wall"]),
        none=True,
    )
    step("an equal camera", lambda: setattr(a.renderer, "camera", f.Camera(view.copy())), none=True)
    step("camera changed and back", lambda: setattr(a.renderer, "camera", f.Camera(view, near=0.3)),
         lambda: setattr(a.renderer, "camera", camera), none=True)  # fmt: skip
    step("an equal transform", place(wall, np.array(old)), none=True)
    # What is a reason, and what was not needed in between.
    step("hidden", show(tree, False))
    step("shown again", show(tree, True))
    assert a.allowed[id(textures["tree"])] > 0
    step("moved", place(wall, f.translation(-0.3, 0.8, -0.8) @ f.rotation("y", 20)))
    step("moved back", place(wall, old))
    step("another texture", material(wall, texture=textures["spare"]))
    step("the first texture again", material(wall, texture=textures["wall"]))
    step("camera", lambda: setattr(a.renderer, "camera", f.Camera(f.look_at((0.02, 1.6, 4), (0, 0.5, 0)))))
    assert a.allowed == a.needed
    step("nothing after the camera", none=True)
    step("focal", lambda: setattr(a.renderer, "camera", f.Camera(view, focal=1.6)))
    assert a.allowed == a.needed
    step("camera as at first", lambda: setattr(a.renderer, "camera", camera))
    assert a.allowed == a.needed

    # Writes: only values read from a changed texel, at whatever level.
    def write(name, x, y, width, height, same=False):
        def edit():
            texture = textures[name]
            pixels = texture.level(0)[y : y + height, x : x + width] if same else None
            if pixels is None:
                pixels = rng.uniform(0, 1, (height, width, 4))
                pixels[:, :, 3] = rng.integers(0, 2, (height, width)) if name == "tree" else 0.8
            texture.write(x, y, pixels)

        return edit

    def partly(name):
        allowed, needed = a.allowed[id(textures[name])], a.needed[id(textures[name])]
        assert 0 < allowed < needed, f"the test itself is unsuitable: {name} {allowed} of {needed}"

    spots = {
        "ground": [(0, 0, 1, 1), (63, 17, 1, 1), (20, 30, 3, 2), (32, 0, 1, 64)],
        "wall": [(0, 0, 1, 1), (7, 7, 1, 1), (3, 4, 2, 1), (0, 5, 8, 1)],
        "tree": [(0, 0, 1, 1), (9, 3, 2, 2), (15, 0, 1, 8)],
        "pane": [(0, 0, 1, 1), (3, 31, 1, 1), (1, 12, 2, 3)],
        "mark": [(0, 0, 1, 1), (31, 1, 1, 1), (10, 0, 3, 1)],
        "blocks": [(5, 5, 1, 1), (0, 15, 16, 1)],
    }
    for name, rects in spots.items():
        for k, rect in enumerate(rects):
            step(f"write {name} {rect}", write(name, *rect))
            if k == 0 and name in ("ground", "wall", "blocks"):
                partly(name)
    step("write the same values", write("wall", 6, 1, 1, 1, same=True))
    step("two writes", write("ground", 1, 1, 2, 2), write("ground", 40, 50, 4, 4))
    partly("ground")
    step("writes to several", write("wall", 2, 2, 1, 1), write("mark", 4, 1, 1, 1), write("pane", 0, 3, 1, 1))
    step("a write to a texture nobody uses", write("spare", 0, 0, 8, 8), none=True)

    def refused():
        with pytest.raises(ValueError):
            textures["wall"].write(7, 7, np.zeros((2, 2, 4)))

    step("a refused write", refused, none=True)
    step("write all", write("ground", 0, 0, 64, 64))
    step("after all that", none=True)
    step("written while hidden", show(pane, False))
    step("and written", write("pane", 0, 0, 2, 2))
    step("shown", show(pane, True))
    # Each renderer keeps its own values.
    b.step("the other renderer, after all of this")
    write("blocks", 8, 8, 1, 1)()
    b.step("a write seen by the other renderer first")
    step("and by this one later")
    write("wall", 1, 6, 1, 1)()
    step("a write seen by this renderer first")
    b.step("and by the other one later")
    b.step("nothing")
    assert total(b) == 0

    # 7.6: the same value stays the same wherever it comes from.
    texture = counted(rng, 16, 16, "clamp", alpha=0.75)
    scene = f.Scene((0.2, 0.3, 0.4))
    glass = f.Material(texture=texture, mode="blend")
    points, uvs = f.quad(1, 1).positions, f.quad(1, 1).uvs
    # Its texture coordinates keep clear of the borders between texels.
    clear = np.asarray(uvs) * 0.9 + 0.043
    sheet_one = f.Mesh(points, [(0, 1, 2), (0, 2, 3)], clear)
    sheet_two = f.Mesh(points, [(0, 1, 3), (1, 2, 3)], clear)
    lean = f.translation(0.25, 0.125, -2.5) @ f.rotation("y", 27) @ f.rotation("x", 13)
    facing = f.translation(-0.25, 0.125, -2)
    one, two = scene.add(sheet_one, glass, facing), scene.add(sheet_two, glass, lean)
    scene.add(f.quad(4, 4), f.Material((0.4, 0.5, 0.6, 1)), f.translation(0, 0, -6))
    watch = Watch(scene, f.Camera(focal=1.0), 64, 64, 16, [texture], margin=True)
    renderer = watch.renderer

    def go(note, *edits, none=False):
        for edit in edits:
            edit()
        watch.step(note)
        assert not none or total(watch) == 0, "the test itself is unsuitable"
        return total(watch)

    def look(view=None, near=0.1, far=1000.0):
        return lambda: setattr(renderer, "camera", f.Camera(view, focal=1.0, near=near, far=far))

    everything = go("both sheets")
    go("nearer near and far", look(near=0.25, far=50.0), none=True)
    go("a move of everything", place(one, f.translation(1, -2, 4) @ facing),
       place(two, f.translation(1, -2, 4) @ lean), look(view=f.translation(-1, 2, -4)), none=True)  # fmt: skip
    go("and back", place(one, facing), place(two, lean), look(), none=True)
    go("twice as far and as large", place(one, f.scaling(2, 2, 2) @ facing), none=True)
    go("and the other one", place(two, f.scaling(0.5, 0.5, 0.5) @ lean), none=True)
    # 64 pixels, focal 1, distance 2: 1/16 is one pixel.
    go("by whole pixels", place(one, f.translation(3 / 16, -2 / 16, 0) @ facing), none=True)
    go("into other tiles", place(one, f.translation(-9 / 16, 8 / 16, 0) @ facing), none=True)
    go("back", place(one, facing), none=True)
    go("they change places", place(one, lean), place(two, facing), none=True)
    three = scene.add(sheet_two, glass, lean)
    go("a third one", none=True)
    go("the first one goes", lambda: scene.remove(one), none=True)
    go("a new one with an equal mesh", lambda: scene.remove(three),
       lambda: scene.add(f.Mesh(points, [(2, 3, 0), (2, 0, 1)], clear), glass, lean), none=True)  # fmt: skip
    some = go("half a pixel", place(two, f.translation(1 / 32, 0, 0) @ facing))
    assert 0 < some < everything, "the test itself is unsuitable"
    go("and back", place(two, facing))
    # A write and a move at once: only what was read from the changed texels.
    for k, (x, y) in enumerate(((3, 4), (12, 9), (7, 7))):
        moved = f.translation((k + 1) / 16, -k / 16, 0) @ facing
        some = go(f"written and moved, {k}", place(two, moved),
                  lambda x=x, y=y: texture.write(x, y, rng.uniform(0.2, 0.8, (1, 2, 4))))  # fmt: skip
        assert 0 < some < everything // 2, "the test itself is unsuitable"
    go("nothing after that", none=True)

    # Equal u and v with another footprint are another value.
    texture = counted(rng, 64, 64, "clamp", alpha=0.75)
    scene = f.Scene((0.2, 0.3, 0.4))
    size = scene.add(sheet_one, f.Material(texture=texture), facing @ f.scaling(3, 3, 1))
    watch = Watch(scene, f.Camera(focal=1.0), 64, 64, 16, [texture], margin=True)
    watch.step("48 pixels wide")
    for note, scale in (("16 pixels wide", 1), ("48 pixels wide again", 3)):
        size.transform = f.translation(-0.25, 0.125, -2) @ f.scaling(scale, scale, 1)
        watch.step(note)
        assert watch.allowed == watch.needed, "the test itself is unsuitable"


def test_12_texture_writes():
    rng = np.random.default_rng(12)
    for width, height in ((16, 16), (32, 4), (1, 16), (64, 2)):
        texture = noise(rng, width, height)
        for _ in range(25):
            x, y = int(rng.integers(width)), int(rng.integers(height))
            w, h = int(rng.integers(1, width - x + 1)), int(rng.integers(1, height - y + 1))
            before = texture.level(0)
            pixels = rng.uniform(0, 1, (h, w, 4))
            texture.write(x, y, pixels)
            before[y : y + h, x : x + w] = pixels
            fresh = f.Texture(before)
            assert texture.levels == fresh.levels
            for k in range(fresh.levels):
                assert (
                    np.abs(texture.level(k) - fresh.level(k)).max() < 1e-12
                ), f"level {k} after {(x, y, w, h)}"
    assert abs(texture.level(texture.levels - 1) - texture.level(0).mean(axis=(0, 1))).max() < 1e-12
    # Seen by renderers that drew the texture before, however it is used.
    texture = noise(rng, 32, 32, alpha=1.0)
    scene = f.Scene((0.5, 0.5, 0.5))
    wall = scene.add(f.quad(2, 2), f.Material(texture=texture), at(-0.4, 0, 2) @ f.rotation("y", 60))
    scene.add(f.quad(1, 1), f.Material((1, 0, 0, 0.5), texture, "blend"), at(0.5, 0, 1.8))
    scene.add(
        f.quad(0.5, 0.5), f.Material((0, 1, 0, 1), texture), at(-0.4, 0, 2) @ f.rotation("y", 60), on=wall
    )
    camera = f.Camera()
    renderer = f.Renderer(scene, camera, 64, 64, 16)
    renderer.render()
    for x, y, w, h in ((3, 5, 1, 1), (0, 0, 32, 32), (7, 9, 13, 5), (31, 31, 1, 1)):
        texture.write(x, y, rng.uniform(0, 1, (h, w, 4)))
        compare(renderer.render(), model.render(scene, camera, 64, 64))
    # A write that is refused changes nothing.
    levels = [texture.level(k) for k in range(texture.levels)]
    for x, y, pixels in (
        (31, 0, np.zeros((1, 2, 4))),
        (-1, 0, np.zeros((1, 1, 4))),
        (0, 0, np.full((2, 2, 4), 2.0)),
    ):
        with pytest.raises(ValueError):
            texture.write(x, y, pixels)
    assert all((texture.level(k) == level).all() for k, level in enumerate(levels))
    assert renderer.render().tiles == ()


def yard(rng):
    """A few objects that touch only some of the tiles."""
    scene = f.Scene((0.2, 0.3, 0.4))
    camera = f.Camera(f.look_at((0, 1.5, 4), (0, 0.3, 0)))
    ground = scene.add(f.floor(3, 4), f.Material(texture=counted(rng, alpha=1.0)))
    left = scene.add(f.box(0.6, 0.6, 0.6), f.Material((1, 0, 0, 1)), f.translation(-1, 0.3, 0))
    right = scene.add(f.box(0.6, 0.6, 0.6), f.Material((0, 1, 0, 1)), f.translation(1, 0.3, 0))
    mark = scene.add(f.floor(0.8, 1), f.Material((0, 0, 1, 1)), f.translation(0, 0.1, 0.8), on=ground)
    pane = scene.add(f.quad(0.7, 0.7), f.Material((1, 1, 1, 0.5), mode="blend"), f.translation(0.9, 0.4, 1))
    return scene, camera, [ground, left, right, mark, pane]


def test_13_redrawn_tiles():
    rng = np.random.default_rng(13)
    scene, camera, (ground, left, right, mark, pane) = yard(rng)
    a, b = Watch(scene, camera), Watch(scene, camera, 80, 80, 24)

    def both(note):
        a.step(note)
        b.step(note)

    both("first")
    old = left.transform
    steps = [
        ("nothing", lambda: None),
        ("move", lambda: setattr(left, "transform", f.translation(-0.4, 0.5, 0.2))),
        ("the same transform again", lambda: setattr(left, "transform", np.array(left.transform))),
        (
            "move back and forth",
            lambda: (
                setattr(left, "transform", old),
                setattr(left, "transform", f.translation(-0.4, 0.5, 0.2)),
            ),
        ),
        ("hide", lambda: setattr(left, "visible", False)),
        ("move while hidden", lambda: setattr(left, "transform", old)),
        ("material while hidden", lambda: setattr(left, "material", f.Material((1, 1, 0, 1)))),
        ("show", lambda: setattr(left, "visible", True)),
        ("equal material", lambda: setattr(right, "material", f.Material((0, 1, 0, 1)))),
        ("order of objects that share no tile", lambda: scene.to_front(left)),
        ("order", lambda: scene.to_front(ground)),
        ("order back", lambda: scene.to_back(ground)),
        ("take the decal off", lambda: setattr(mark, "on", None)),
        ("put it on something else", lambda: setattr(mark, "on", right)),
        ("and back", lambda: setattr(mark, "on", ground)),
        ("base of glass", lambda: setattr(ground, "material", f.Material((1, 0, 1, 0.5), mode="blend"))),
        ("base solid", lambda: setattr(ground, "material", f.Material((1, 0, 1, 1)))),
        ("base removed", lambda: scene.remove(ground)),
        ("pane solid", lambda: setattr(pane, "material", f.Material((1, 1, 1, 1)))),
        ("remove", lambda: scene.remove(right)),
        ("background", lambda: setattr(scene, "background", (0.9, 0.9, 0.9))),
        ("equal background", lambda: setattr(scene, "background", [0.9, 0.9, 0.9])),
        ("add", lambda: scene.add(f.box(0.3, 0.3, 0.3), None, f.translation(0.2, 1, 0))),
        ("add and remove", lambda: scene.remove(scene.add(f.box(3, 3, 3)))),
    ]
    for note, edit in steps:
        edit()
        both(note)
    # The order decides among equal distances, among decals and between glass and solid.
    scene2 = f.Scene()
    place = at(-0.6, 0, 2)
    items = [scene2.add(f.quad(1, 1), f.Material((k / 3, 1, 0, 1)), place) for k in range(3)]
    for k in range(2):
        items.append(
            scene2.add(f.quad(0.6, 0.6), f.Material((0, k, 1, 0.5), mode="blend"), place, on=items[2])
        )
    items.append(scene2.add(f.quad(0.8, 0.8), f.Material((1, 1, 1, 0.5), mode="blend"), place))
    watch = Watch(scene2, f.Camera())
    watch.step("first")
    for k in (4, 3, 5, 2, 0, 5, 2, 4):
        scene2.to_front(items[k])
        watch.step(f"object {k} to the front")
        scene2.to_back(items[(k + 2) % 6])
        watch.step(f"object {(k + 2) % 6} to the back")
    # Only one of the renderers sees the steps in between.
    for x in (0.3, 0.6, 0.9):
        left.transform = f.translation(x, 0.4, 0)
        a.step("one of two")
    b.step("the other")
    # Cameras are compared by value; each renderer has its own.
    same = f.Camera(f.look_at((0, 1.5, 4), (0, 0.3, 0)))
    a.renderer.camera = same
    a.step("equal camera")
    a.renderer.camera = f.Camera(f.look_at((1, 1.5, 4), (0, 0.3, 0)))
    both("camera of one")
    a.renderer.camera = f.Camera(f.look_at((0, 1, 1.5), (0, 0, 0)), near=0.3)
    a.step("near")
    left.transform = f.translation(0, 0.2, 1)
    both("cut at near")
    # A frame belongs to the caller.
    frame = a.renderer.render()
    copies = [array.copy() for array in (frame.color, frame.distance, frame.owner)]
    left.transform = f.translation(-0.5, 0.2, 0.5)
    a.step("after keeping a frame")
    for array, copy in zip((frame.color, frame.distance, frame.owner), copies, strict=True):
        assert (array == copy).all(), "a later call changed an earlier frame"
    scribbled = a.renderer.render()
    for array in (scribbled.color, scribbled.distance, scribbled.owner):
        array[...] = 7
    a.step("after writing to a frame")
    # One texture and one mesh in two scenes.
    texture = counted(rng, alpha=0.7)
    mesh, material = f.quad(1, 1), f.Material(texture=texture)
    watches = []
    for shift in (-0.5, 0.5):
        scene = f.Scene()
        scene.add(mesh, material, at(shift, 0, 2))
        scene.add(mesh, None, at(-1.2 * shift, 0, 2.5))
        watches.append(Watch(scene, f.Camera(), 64, 48))
    for k in range(4):
        for watch in watches[: 1 + k % 2]:
            watch.step(f"shared texture {k}")
        if k != 1:
            texture.write(k, k, rng.uniform(0, 1, (3, 5, 4)))


def near_by(values):
    """The nearest multiples of 2**-20, for which 7.3 holds."""
    return np.round(np.asarray(values, dtype=float) * 2**20) / 2**20


def moved(x, y, z):
    return near_by(f.translation(x, y, z))


def soup(rng, corners, colors=None):
    """A mesh of separate triangles."""
    corners = near_by(corners).reshape(-1, 3)
    uvs = near_by(rng.uniform(0, 1, (len(corners), 2)))
    colors = None if colors is None else near_by(colors)
    return f.Mesh(corners, np.arange(len(corners)).reshape(-1, 3), uvs, colors)


class Meter:
    """A renderer whose later frames are measured against the limit of 7.3."""

    def __init__(self, scene, camera=None, width=64, height=64, tile=32):
        self.scene, self.size = scene, (width, height, tile)
        self.camera = f.Camera(focal=1.5, near=0.125, far=100.0) if camera is None else camera
        self.renderer = f.Renderer(scene, self.camera, *self.size)
        self.renderer.render()

    def sizes(self):
        return Sizes(self.scene, self.camera, *self.size)

    def values(self):
        """How many values the frame of the scene as it is now needs, at all samples of all surfaces."""
        if all(item.material.texture is None for item in self.scene.objects):
            return 0
        expected = model.render(self.scene, self.camera, *self.size[:2])
        return sum(int(use.needed.sum()) for use in expected.uses.values())

    def step(self, note, *changes):
        """Every change is a function that returns the objects it changed."""
        before, values = self.sizes(), self.values()
        changed = {item.id: len(item.mesh.triangles) for change in changes for item in change()}
        most = limit(before, self.sizes(), changed, values)
        frames = []
        spent = work(lambda: frames.append(self.renderer.render()))
        assert spent <= most, f"{note}: the work is {spent}, the limit {most} ({spent / most:.2f} times)"
        fresh = f.Renderer(self.scene, self.camera, *self.size).render()
        assert (frames[0].owner == fresh.owner).all(), f"{note}: the frame is wrong"
        assert np.abs(frames[0].color - fresh.color).max() <= 2.01e-5, f"{note}: the frame is wrong"

    def setting(self, note, item, **properties):
        def change():
            for name, value in properties.items():
                setattr(item, name, value)
            return [item]

        self.step(note, change)

    def moving(self, note, item, places):
        for k, place in enumerate(places):
            self.setting(f"{note}, move {k}", item, transform=moved(*place))


def test_14_cost():
    rng = np.random.default_rng(14)

    # 7.4: a thousand triangles of about 20 samples.
    corners = []
    for _ in range(1000):
        x, y, w = rng.uniform(-0.9, 0.9), rng.uniform(-0.65, 0.65), rng.uniform(3, 9)
        turn = rng.uniform(0, 2 * math.pi)
        for k in range(3):
            a = turn + k * 2 * math.pi / 3
            corners.append((w * (x + 0.0205 * math.cos(a)), w * (y + 0.0205 * math.sin(a)), -w))
    mesh = f.Mesh(corners, np.arange(3000).reshape(1000, 3), rng.uniform(0, 4, (3000, 2)))
    scene = f.Scene()
    scene.add(mesh, f.Material(texture=noise(rng, 64, 64)))
    renderer = f.Renderer(scene, f.Camera(focal=1.6), 320, 240)
    start = time.process_time()
    renderer.render()
    assert time.process_time() - start < 20

    # 7.3, in one scene after the other. First a small yard, and every kind of change.
    small = f.quad(0.125, 0.125)
    box = f.Mesh(near_by(f.box(0.25, 0.25, 0.25).positions), f.box().triangles, f.box().uvs)
    red = f.Material((1, 0, 0, 1))
    scene = f.Scene((0.25, 0.5, 0.75))
    wall = scene.add(f.quad(4, 4), f.Material(texture=noise(rng, 32, 32)), moved(0, 0, -4))
    item = scene.add(box, red, moved(0.25, 0, -2))
    mark = scene.add(f.quad(0.5, 0.5), f.Material((0, 1, 0, 0.5), mode="blend"), moved(-1, 1, -4), on=wall)
    meter = Meter(scene, width=96, height=64, tile=16)
    meter.step("nothing changed")
    meter.moving("a box", item, [(0.25, 0.125, -2), (-0.25, 0.25, -2), (0.25, 0, -2)])
    meter.setting("a colour", item, material=f.Material((0, 0, 1, 1)))
    meter.setting("a decal", mark, transform=moved(1, 1, -4))
    meter.setting("a decal of nothing", mark, on=None)
    meter.setting("invisible", item, visible=False)
    meter.setting("visible", item, visible=True)
    meter.step("another texel", lambda: wall.material.texture.write(3, 4, np.zeros((1, 1, 4))) or [wall])
    meter.step("to the back", lambda: scene.to_back(item) or [item])
    meter.step("removed", lambda: scene.remove(item) or [item])
    meter.step("added", lambda: [scene.add(box, red, moved(0, 0, -2))])

    # Many objects, none of which has to do with the change; some are in no tile at all.
    scene = f.Scene()
    others = []
    for k in range(3000):
        x, y = 0.0234375 * (k % 80) - 0.9375, 0.0078125 * (k // 80) + 0.5
        others.append(scene.add(small, None, moved(x, y, -2 if k % 8 else 2)))
    item = scene.add(small, red, moved(0, -0.5, -2))
    meter = Meter(scene, width=128, height=128, tile=32)
    meter.moving("many objects elsewhere", item, [(0.0625, -0.5, -2), (0, -0.5, -2)])
    meter.setting("many objects elsewhere, a colour", item, material=f.Material((0, 0, 1, 1)))
    meter.step("many objects elsewhere, to the back", lambda: scene.to_back(item) or [item])
    meter.step("many objects elsewhere, one invisible", lambda: scene.remove(others[8]) or [others[8]])

    # Many textures, and tiles that show them.
    scene = f.Scene()
    texture = noise(rng, 16, 16)
    scene.add(f.quad(0.5, 0.5), f.Material(texture=texture), moved(0, -0.75, -2))
    for k in range(240):
        place = moved(0.0859375 * (k % 24) - 1, 0.125 * (k // 24), -2)
        scene.add(small, f.Material(texture=noise(rng, 2, 2)), place)
    item = scene.add(small, f.Material(texture=texture), moved(0, -0.5, -1.875))
    meter = Meter(scene, width=192, height=192, tile=8)
    meter.moving("many textures elsewhere", item, [(0.0625, -0.5, -1.875)])

    # A dense mesh, of which few triangles are near the change.
    n = 90
    x, y = np.indices((n, n)).reshape(2, -1) / 16 - n / 32
    z = rng.uniform(-4.25, -4, n * n)
    step = 1 / 16
    corners = np.stack(
        [np.stack([x, y, z], 1), np.stack([x + step, y, z], 1), np.stack([x, y + step, z], 1)], axis=1
    )
    for colors in (None, rng.uniform(0, 1, (3 * n * n, 4))):
        scene = f.Scene()
        scene.add(soup(rng, corners, colors))
        item = scene.add(small, red, moved(0, 0, -1))
        meter = Meter(scene, width=128, height=128, tile=16)
        meter.moving("a dense mesh", item, [(0.03125, 0, -1)])

    # Surfaces that cross each other, in one mesh and as objects; every sample has another order.
    count = 150
    corners = np.empty((count, 3, 3))
    corners[:, :, :2] = np.array(((-2, -2), (2, -2), (0, 2))) + rng.uniform(-0.125, 0.125, (count, 1, 2))
    corners[:, :, 2] = -3 + rng.uniform(-0.625, 0.625, (count, 3))
    clear = f.Material((1, 1, 1, 0.25), noise(rng, 16, 16), "cutout")
    plain = f.Material((1, 1, 1, 0.25), None, "cutout")
    glass = f.Material((1, 1, 1, 0.25), None, "blend")
    for note, material, apart in (
        ("crossing cutouts", clear, False),
        ("crossing cutouts", plain, False),
        ("crossing cutouts, each an object", plain, True),
        ("crossing panes", glass, False),
        ("crossing panes, each an object", glass, True),
    ):
        scene = f.Scene((0.5, 0.5, 0.5))
        for part in corners if apart else [corners]:
            scene.add(soup(rng, part), material)
        item = scene.add(small, red, moved(0, 0, -1))
        meter = Meter(scene, width=32, height=32)
        meter.moving(note, item, [(0.03125, 0, -1)])

    # Sheets that are nearly or exactly one, and decals on each other.
    scene = f.Scene()
    for k in range(150):
        depth = -5 + (k % 3) * 2.0**-20
        scene.add(soup(rng, [(-9, -9, -5), (9, -9, -5), (0, 9, depth)]), f.Material((k / 150, 0, 0, 1)))
    item = scene.add(small, red, moved(0, 0, -1))
    meter = Meter(scene, width=32, height=32)
    meter.moving("sheets on each other", item, [(0.03125, 0, -1)])
    scene = f.Scene()
    base = scene.add(f.quad(4, 4), None, moved(0, 0, -3))
    for k in range(150):
        scene.add(f.quad(3, 3), (plain, glass)[k % 2], moved(0, 0, -3), on=base)
    item = scene.add(small, red, moved(0, 0, -1))
    meter = Meter(scene, width=32, height=32)
    meter.moving("decals on each other", item, [(0.03125, 0, -1)])

    # Panes with a texture; many frames and many other renderers before.
    scene = f.Scene()
    texture = f.Material((1, 1, 1, 0.5), noise(rng, 16, 16), "blend")
    for k in range(8):
        scene.add(f.quad(4, 4), texture, moved(0, 0, -4 - k / 8))
    item = scene.add(small, red, moved(0, 0, -2))
    meter = Meter(scene, tile=16)
    others = [f.Renderer(scene, meter.camera, 8, 8) for _ in range(20)]
    for k in range(120):
        item.transform = moved(k / 1024, 0, -2)
        meter.renderer.render()
        others[k % 20].render()
    meter.moving("many frames before", item, [(0.25, 0, -2)])

    # Many changes at once: only their sum counts.
    scene = f.Scene()
    parts = [scene.add(small, red, moved(k % 20 / 16 - 0.625, k // 20 / 16 - 0.5, -2)) for k in range(300)]
    meter = Meter(scene, tile=16)

    def recolored():
        for part in parts:
            part.material = f.Material((0, 1, 0, 1))
        return parts

    meter.step("many objects changed", recolored)


def test_15_random_scenes():
    for seed in range(1, 25):
        rng = np.random.default_rng([15, SEED + seed])
        world = random_scene(rng)
        watch = Watch(world.scene, world.camera, world.width, world.height, world.tile, world.textures)
        watch.step(f"seed {seed}, first frame")
        for k in range(6):
            note = world.edit(rng)
            watch.renderer.camera = world.camera
            watch.step(f"seed {seed}, step {k}: {note}")
