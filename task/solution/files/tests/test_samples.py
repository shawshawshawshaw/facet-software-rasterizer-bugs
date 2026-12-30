"""What the samples of a frame show, checked against the formulas of the contract (sections 2 to 5)."""

import itertools
import math

import numpy as np
from numpy.typing import NDArray

import facet as f

Array = NDArray[np.float64]
GREY = (0.5, 0.5, 0.5)
RED, GREEN = f.Material((1, 0, 0, 1)), f.Material((0, 1, 0, 1))
CAMERA = f.Camera(focal=2.0, near=0.5, far=100.0)
"""With an image 64 pixels high, a point at distance 1 lies 64 * (x, -y) pixels from the image's centre."""


def draw(scene: f.Scene, camera: f.Camera = CAMERA, width: int = 64, height: int = 64) -> f.Frame:
    return f.Renderer(scene, camera, width, height).render()


def at(x: float, y: float, w: float) -> Array:
    return f.translation(x, y, -w)


def close(found: Array, expected: object) -> bool:
    """Equal colours, up to what 1.6 allows."""
    return bool(np.allclose(found, np.asarray(expected, dtype=np.float64), rtol=0, atol=1.1e-5))


def noise(seed: int, width: int, height: int) -> Array:
    pixels = np.random.default_rng(seed).uniform(0, 1, (height, width, 4))
    pixels[:, :, 3] = 1
    return pixels


class Surface:
    """``quad(1, 1)`` with a transform: distance and texture coordinates at every sample, by the formulas."""

    def __init__(self, placed: Array, camera: f.Camera, width: int, height: int) -> None:
        # A ray w * (dx, dy, -1) meets the plane where placed @ (x, y, 0, 1) lies on it.
        inverse = np.linalg.inv(placed[:3][:, [0, 1, 3]])
        s = camera.focal * height / 2
        rows, columns = np.indices((height, width))
        rays = np.stack(
            [(columns + 0.5 - width / 2) / s, (height / 2 - rows - 0.5) / s, -np.ones(rows.shape)]
        )
        # (x, y, 1) / w is linear on the screen, so u and v are quotients of linear functions.
        x, y, self.nearness = np.tensordot(inverse, rays, 1)
        self.u, self.v = x / self.nearness + 0.5, 0.5 - y / self.nearness
        self.inside = (abs(self.u - 0.5) < 0.499) & (abs(self.v - 0.5) < 0.499) & (self.nearness > 0)
        by_x, by_y = inverse[:, 0] / s, -inverse[:, 1] / s
        self.slopes = [
            [(d[i] - value * d[2]) / self.nearness for d in (by_x, by_y)]
            for i, value in enumerate((x / self.nearness, y / self.nearness))
        ]

    def value(self, texture: f.Texture) -> Array:
        """The texture's value (4.2 and 4.3), for wrap="repeat"."""
        lengths = [np.hypot(texture.width * a, texture.height * b) for a, b in zip(*self.slopes, strict=True)]
        level = np.clip(np.log2(np.maximum(np.maximum(*lengths), 1e-9)), 0, texture.levels - 1)
        whole = np.floor(level).astype(int)
        result: Array = np.zeros((*level.shape, 4))
        for k in range(texture.levels):
            weight = np.where(whole == k, 1 - (level - whole), np.where(whole == k - 1, level - whole, 0.0))
            result += weight[:, :, None] * bilinear(texture.level(k), self.u, self.v)
        return result


def bilinear(pixels: Array, u: Array, v: Array) -> Array:
    height, width = pixels.shape[:2]
    x, y = u * width - 0.5, v * height - 0.5
    column, row = np.floor(x).astype(int), np.floor(y).astype(int)
    result: Array = np.zeros((*u.shape, 4))
    for i, j in itertools.product((0, 1), (0, 1)):
        weight = abs(1 - i - (x - column)) * abs(1 - j - (y - row))
        result += weight[:, :, None] * pixels[(row + j) % height, (column + i) % width]
    return result


def test_textures_follow_perspective_and_level() -> None:
    camera = f.Camera(focal=1.5, near=0.1, far=100.0)
    views = [
        at(0, 0, 1.2) @ f.rotation("y", 65),
        at(0.1, 0, 1.4) @ f.rotation("x", -74) @ f.rotation("z", 20) @ f.scaling(2, 2, 1),
        at(0, 0, 6),
    ]
    for size, placed in itertools.product(((4, 4), (64, 64), (128, 16)), views):
        texture = f.Texture(noise(1, *size))
        scene = f.Scene()
        scene.add(f.quad(1, 1), f.Material(texture=texture), placed)
        frame = draw(scene, camera, 80, 64)
        surface = Surface(placed, camera, 80, 64)
        inside = surface.inside
        assert inside.sum() > 50
        assert np.allclose(frame.color[inside], surface.value(texture)[inside][:, :3], rtol=0, atol=1.1e-5)
        assert np.allclose(frame.distance[inside], 1 / surface.nearness[inside], rtol=1.1e-6, atol=0)


def test_vertex_colours_follow_perspective() -> None:
    ends = [(-1, -1, -1), (3, -3, -3), (3, 3, -3), (-1, 1, -1)]
    shades = [(0, 0, 0, 1), (1, 1, 1, 1), (1, 1, 1, 1), (0, 0, 0, 1)]
    scene = f.Scene()
    scene.add(f.Mesh(ends, [(0, 1, 2), (0, 2, 3)], colors=shades))
    frame = draw(scene, f.Camera(focal=1.0), 65, 65)
    assert abs(frame.color[32, 32, 0] - 0.25) < 2e-5


def test_the_nearer_surface_is_shown_at_every_distance() -> None:
    for w, near, far in ((0.05, 0.001, 1e7), (1.0, 0.001, 1e7), (500.0, 0.01, 1e6), (70.0, 0.1, 100.0)):
        for front_first, turn in itertools.product((True, False), (0, 40)):
            placed = at(0, 0, w) @ f.rotation("y", turn)
            parts = [
                (f.quad(0.5 * w, 0.5 * w), RED, placed @ f.translation(0, 0, 5e-6 * w)),
                (f.quad(w, w), GREEN, placed),
            ]
            scene = f.Scene()
            for part in parts if front_first else parts[::-1]:
                scene.add(*part)
            color = draw(scene, f.Camera(focal=1.0, near=near, far=far)).color
            assert np.allclose(color[26:38, 28:36], (1, 0, 0), rtol=0, atol=1e-5)
            assert np.allclose(color[32, 23], (0, 1, 0), rtol=0, atol=1e-5)


def flat(points: list[tuple[float, float]], triangles: list[tuple[int, int, int]]) -> f.Mesh:
    """A mesh at distance 1 from pixel positions relative to the centre of an image 64 pixels high."""
    return f.Mesh([(x / 64, -y / 64, -1) for x, y in points], triangles)


def test_samples_on_edges() -> None:
    square = [(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)]
    expected = np.full((64, 64), -1)
    expected[29:34, 29:34] = 0
    for i, j, k in itertools.permutations(range(3)):
        for second in ((0, 2, 3), (3, 2, 0), (2, 3, 0)):
            scene = f.Scene((0, 0, 0))
            glass = f.Material((1, 1, 1, 0.5), mode="blend")
            scene.add(flat(square, [(i, j, k), second]), glass)
            color = draw(scene).color[:, :, 0]
            assert np.allclose(color, np.where(expected == 0, 0.5, 0.0), rtol=0, atol=1e-5)


def test_far_away_corners_and_the_near_plane() -> None:
    camera = f.Camera(focal=2.0, near=0.001, far=1e7)
    for size in (100.0, 5000.0, 900000.0):
        # The edge from the lower left to the upper right crosses the image through its centre.
        reach = [(-size, -size / 3, -1), (size, size / 3, -1), (-size, size / 3, -1)]
        scene = f.Scene()
        scene.add(f.Mesh(reach, [(0, 1, 2)]), RED)
        rows, columns = np.indices((64, 64)) + 0.5 - 32
        above = -rows - columns / 3
        owner = draw(scene, camera).owner
        assert (owner[above > 0.01] == 0).all() and (owner[above < -0.01] == -1).all()
    # A floor from behind the eye to the horizon: the distance at each row is known.
    for near in (0.001, 0.8):
        scene = f.Scene()
        scene.add(f.floor(2000, 7), GREEN, f.translation(0, -0.5, 0))
        frame = draw(scene, f.Camera(focal=2.0, near=near, far=30.0))
        rows = np.arange(64) + 0.5 - 32
        below = rows > 0
        w = np.where(below, 32.0 / np.where(below, rows, 1), np.inf)
        w[(w < near) | (w > 30)] = np.inf
        assert np.allclose(frame.distance[:, 32], w, rtol=1.1e-6)


def test_no_gaps_and_nothing_twice() -> None:
    rng = np.random.default_rng(5)
    n = 8
    for placed, near in (
        (at(0.01, 0.02, 1), 0.1),
        (at(0, -0.3, 1) @ f.rotation("x", -85) @ f.scaling(9, 9, 1), 0.3),
        (at(0, 0, 40) @ f.rotation("y", 75) @ f.scaling(3000, 6000, 1), 0.01),
    ):
        x, y = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
        points = np.stack([x, y, np.zeros_like(x)], axis=2)
        points[1:-1, 1:-1, :2] += rng.uniform(-0.08, 0.08, (n - 1, n - 1, 2))
        triangles = []
        for r, c in itertools.product(range(n), range(n)):
            a, b, d, e = (
                r * (n + 1) + c,
                r * (n + 1) + c + 1,
                (r + 1) * (n + 1) + c + 1,
                (r + 1) * (n + 1) + c,
            )
            for corners in ((a, b, d), (a, d, e)) if rng.random() < 0.5 else ((a, b, e), (b, d, e)):
                triangles.append([corners[i] for i in rng.permutation(3)])
        camera = f.Camera(focal=2.0, near=near, far=1e6)
        glass = f.Material((1, 1, 1, 0.5), mode="blend")
        pictures = []
        for mesh in (f.Mesh(points.reshape(-1, 3), triangles), f.quad(1.9, 1.9)):
            scene = f.Scene((0, 0, 0))
            scene.add(mesh, glass, placed)
            pictures.append(draw(scene, camera).color[:, :, 0])
        image, smaller = pictures
        once = np.isclose(image, 0.5, rtol=0, atol=1.1e-5)
        assert (once | np.isclose(image, 0.0, rtol=0, atol=1.1e-5)).all()
        inside = np.isclose(smaller, 0.5, rtol=0, atol=1.1e-5)
        inside[1:-1, 1:-1] &= inside[2:, 1:-1] & inside[:-2, 1:-1] & inside[1:-1, 2:] & inside[1:-1, :-2]
        assert inside.sum() > 100 and once[1:-1, 1:-1][inside[1:-1, 1:-1]].all()


def test_the_latest_of_equally_distant_surfaces() -> None:
    placed = at(0, 0, 2) @ f.rotation("y", 30)
    scene = f.Scene()
    items = [scene.add(f.quad(), RED, placed) for _ in range(3)]
    assert set(np.unique(draw(scene).owner)) == {-1, items[2].id}
    scene.to_front(items[0])
    assert set(np.unique(draw(scene).owner)) == {-1, items[0].id}
    scene.to_back(items[0])
    assert set(np.unique(draw(scene).owner)) == {-1, items[2].id}
    # Glass at the distance of a solid surface is seen only if it is later.
    scene = f.Scene()
    glass = scene.add(f.quad(), f.Material((0, 0, 1, 0.5), mode="blend"), placed)
    scene.add(f.quad(), RED, placed)
    assert np.allclose(draw(scene).color[32, 32], (1, 0, 0), rtol=0, atol=1e-5)
    scene.to_front(glass)
    assert close(draw(scene).color[32, 32], (0.5, 0, 0.5))
    # Of the triangles of one object, the one with the higher index.
    corners = f.quad().positions[[0, 1, 2, 0, 1, 2]]
    shades = [(1, 0, 0, 1)] * 3 + [(0, 1, 0, 1)] * 3
    for order, color in (([(0, 1, 2), (3, 4, 5)], (0, 1, 0)), ([(3, 4, 5), (0, 1, 2)], (1, 0, 0))):
        scene = f.Scene()
        scene.add(f.Mesh(corners, order, colors=shades), None, at(0, 0, 1.0))
        assert close(draw(scene).color[40, 40], color)


def test_holes_hide_nothing() -> None:
    pixels = np.ones((2, 2, 4))
    pixels[0, 0, 3] = pixels[1, 1, 3] = 0
    leaf = f.Material(texture=f.Texture(pixels), mode="cutout")
    for back_first in (True, False):
        scene = f.Scene(GREY)
        parts = [(f.quad(2, 2), GREEN, at(0, 0, 3)), (f.quad(), leaf, at(0, 0, 1.5))]
        for part in parts if back_first else parts[::-1]:
            scene.add(*part)
        frame = draw(scene)
        # The centres of the four texels: two holes, two leaves.
        for (row, column), hole in zip(((21, 21), (21, 42), (42, 21), (42, 42)), (1, 0, 0, 1), strict=True):
            assert close(frame.color[row, column], (0, 1, 0) if hole else (1, 1, 1))
            assert abs(frame.distance[row, column] - (3 if hole else 1.5)) < 1e-5
    # The vertex colour and the material count for the alpha as well.
    scene = f.Scene(GREY)
    faint = f.Mesh(f.quad().positions, f.quad().triangles, colors=[(1, 1, 1, 0.7)] * 4)
    item = scene.add(faint, f.Material((1, 1, 1, 0.6), mode="cutout", cutoff=0.5), at(0, 0, 1.5))
    assert (draw(scene).owner == -1).all()
    item.material = f.Material((1, 1, 1, 0.6), mode="cutout", cutoff=0.4)
    assert (draw(scene).owner[20:44, 20:44] == item.id).all()


def test_glass_is_sorted_at_every_sample() -> None:
    colors = [(1.0, 0.0, 0.0, 0.5), (0.0, 0.0, 1.0, 0.5)]
    turns = (50, -50)
    for order in ((0, 1), (1, 0)):
        scene = f.Scene((0, 1, 0))
        for k in order:
            scene.add(
                f.quad(2, 2), f.Material(colors[k], mode="blend"), at(0, 0, 3) @ f.rotation("y", turns[k])
            )
        color = draw(scene).color
        # Turned by 50 degrees, the red pane is farther on the right, the blue one on the left.
        slope = math.tan(math.radians(50))
        for column in (23, 28, 35, 40):
            dx = (column + 0.5 - 32) / 64
            distances = [3 / (1 - dx * slope), 3 / (1 + dx * slope)]
            nearer = 0 if distances[0] < distances[1] else 1
            expected = np.array([0.0, 0.25, 0.0]) + 0.5 * np.array(colors[nearer][:3])
            expected += 0.25 * np.array(colors[1 - nearer][:3])
            assert close(color[32, column], expected)


def test_decals_belong_to_one_object() -> None:
    turned = at(0, 0, 2) @ f.rotation("y", 40)
    for shift in (0.0, 0.1, -0.1):
        scene = f.Scene(GREY)
        wall = scene.add(f.quad(1.5, 1.5), GREEN, turned)
        scene.add(f.quad(0.5, 0.5), RED, turned @ f.translation(0, 0, shift), on=wall)
        frame = draw(scene)
        assert (
            np.allclose(frame.color[32, 32], (1, 0, 0), rtol=0, atol=1e-5) and frame.owner[32, 32] == wall.id
        )
        assert abs(frame.distance[32, 32] - 2) < 0.02
        # Another object right in front of the wall does not get the decal.
        poster = scene.add(f.quad(0.6, 0.6), f.Material((0, 0, 1, 1)), turned @ f.translation(0, 0, 1e-4))
        assert np.allclose(draw(scene).color[32, 32], (0, 0, 1), rtol=0, atol=1e-5)
        scene.remove(poster)
        # Without its base there is no decal.
        floor = scene.add(f.quad(2, 2), f.Material((1, 1, 1, 1)), turned @ f.translation(0, 0, -1e-4))
        for change in ("hide", "glass", "remove"):
            if change == "hide":
                wall.visible = False
            elif change == "glass":
                wall.visible = True
                wall.material = f.Material((1, 1, 1, 0.5), mode="blend")
            else:
                scene.remove(wall)
            frame = draw(scene)
            assert (
                np.allclose(frame.color[32, 32], (1, 1, 1), rtol=0, atol=1e-5)
                and frame.owner[32, 32] == floor.id
            )
    # In draw order, mixed or replaced; a cutout has holes here too.
    scene = f.Scene()
    wall = scene.add(f.quad(), f.Material((1, 1, 1, 1)), at(0, 0, 1))
    half = scene.add(f.quad(), f.Material((0, 0, 0, 0.5), mode="blend"), at(0, 0, 0.9), on=wall)
    scene.add(f.quad(), RED, at(0, 0, 1.1), on=wall)
    scene.add(f.quad(), f.Material((0, 1, 0, 0.3), mode="cutout"), at(0, 0, 1), on=wall)
    assert np.allclose(draw(scene).color[32, 32], (1, 0, 0), rtol=0, atol=1e-5)
    scene.to_front(half)
    assert close(draw(scene).color[32, 32], (0.5, 0, 0))


def test_sides_of_mirrored_objects() -> None:
    one_sided = f.Material((1, 0, 0, 1), double_sided=False)
    for flip, front in (((1, 1, 1), 1), ((-1, 1, 1), 1), ((-1, -1, 1), 1), ((1, 1, -1), 0), ((-1, 1, -1), 0)):
        for turn in (0, 180):
            scene = f.Scene()
            item = scene.add(f.quad(), one_sided, at(0, 0, 2) @ f.rotation("y", turn) @ f.scaling(*flip))
            assert (draw(scene).owner[32, 32] == item.id) == (front == (turn == 0)), (flip, turn)
    # A triangle that reaches behind the eye keeps its front.
    for order in ((0, 1, 2), (0, 2, 1)):
        scene = f.Scene()
        mesh = f.Mesh([(0, 1, 3), (-2, -1, -3), (2, -1, -3)], [order])
        scene.add(mesh, one_sided)
        towards_the_eye = bool(np.linalg.det(mesh.positions[list(order)]) < 0)
        assert bool((draw(scene).owner >= 0).any()) == towards_the_eye


def test_nothing_is_seen_before_the_near_distance() -> None:
    # A wall beside the eye. The edge of the cut lies 1 / 1024 pixel from the samples of column 15 and is
    # snapped onto them (2.1); the wall's own distance there is a little less than near, or a little more.
    wall = [(-0.5, -9, -1), (-0.5, -9, -9), (-0.5, 9, -9), (-0.5, 9, -1)]
    for offset, owner in ((-1, -1), (1, 0)):
        scene = f.Scene()
        scene.add(f.Mesh(wall, [(0, 1, 2), (0, 2, 3)]))
        frame = draw(scene, f.Camera(focal=2.0, near=32 / (16.5 + offset / 1024)))
        assert (frame.owner[:, 15] == owner).all()
        assert (frame.owner[:, :15] == -1).all() and (frame.owner[:, 16:28] == 0).all()
