"""Lookups: made only where needed (7.5), and no value is looked up twice (7.6, 7.7).

Fewer lookups than needed are fine if the frame is right, so counts are only ever bounded from above, and
every frame is compared with that of a new renderer. Almost all surfaces are rectangles that face the
camera with their corners between pixels, so that the samples they cover can be counted by hand.
"""

import itertools
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

import facet as f

Array = NDArray[np.float64]
CAMERA = f.Camera(focal=2.0, near=0.5, far=100.0)
"""With an image 64 x 64, the point (x, y, -w) lies at X = 32 + 64x/w, Y = 32 - 64y/w."""


class Counted(f.Texture):
    """A texture that counts its lookups."""

    count: int = 0

    def lookup(self, u: NDArray[Any], v: NDArray[Any], footprint: NDArray[Any]) -> NDArray[Any]:
        self.count += len(u)
        return super().lookup(u, v, footprint)


def counted(alpha: float = 1.0, size: int = 16, wrap: str = "repeat", seed: int = 1) -> Counted:
    pixels = np.random.default_rng(seed).uniform(0, 1, (size, size, 4))
    pixels[:, :, 3] = alpha
    return Counted(pixels, wrap)


def rectangle(left: int, top: int, right: int, bottom: int, w: float = 1.0, part: float = 1.0) -> f.Mesh:
    """Covers exactly these pixels, at distance w, with u and v from 0 to ``part``."""
    x0, x1 = (left - 32) * w / 64, (right - 32) * w / 64
    y0, y1 = (32 - top) * w / 64, (32 - bottom) * w / 64
    corners = [(x0, y1, -w), (x1, y1, -w), (x1, y0, -w), (x0, y0, -w)]
    return f.Mesh(corners, [(0, 1, 2), (0, 2, 3)], [(0, part), (part, part), (part, 0), (0, 0)])


def lookups(renderer: f.Renderer, *textures: Counted) -> list[int]:
    """Render, check the frame against a new renderer's, and return the lookups made for it."""
    for texture in textures:
        texture.count = 0
    frame = renderer.render()
    made = [texture.count for texture in textures]
    fresh = f.Renderer(renderer.scene, renderer.camera, *renderer.size).render()
    assert np.array_equal(frame.owner, fresh.owner)
    assert np.allclose(frame.color, fresh.color, rtol=0, atol=2e-5)
    assert np.allclose(frame.distance, fresh.distance, rtol=2e-6, atol=0)
    return made


def at_most(made: list[int], *limits: int) -> None:
    assert all(count <= limit for count, limit in zip(made, limits, strict=True)), (made, limits)


def renderer_of(scene: f.Scene, tile: int = 32) -> f.Renderer:
    return f.Renderer(scene, CAMERA, 64, 64, tile)


def test_nothing_is_looked_up_behind_an_opaque_surface() -> None:
    for back_w, back_first in ((2.0, True), (2.0, False), (1.0, True)):
        back, front = counted(), counted(seed=2)
        scene = f.Scene()
        parts = [
            (rectangle(8, 8, 56, 56, back_w), f.Material(texture=back)),
            (rectangle(24, 24, 40, 40, 1.0), f.Material(texture=front)),
        ]
        for part in parts if back_first else parts[::-1]:
            scene.add(*part)
        at_most(lookups(renderer_of(scene), back, front), 48 * 48 - 256, 256)


def test_one_texture_on_two_objects() -> None:
    # No two samples show the same value: where u and v agree, the footprints differ.
    shared = counted()
    scene = f.Scene()
    scene.add(rectangle(8, 8, 56, 56, 2.0), f.Material(texture=shared))
    scene.add(rectangle(24, 24, 40, 40, 1.0), f.Material((1, 0.5, 0.5, 1), shared))
    at_most(lookups(renderer_of(scene), shared), 48 * 48)


def test_cutouts_are_read_from_the_front_to_the_first_that_is_shown() -> None:
    for order in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2)):
        textures = [counted(0.25), counted(1.0), counted(1.0), counted()]
        modes = ("cutout", "cutout", "cutout", "opaque")
        scene = f.Scene()
        for k in order:
            material = f.Material(texture=textures[k], mode=modes[k])
            scene.add(rectangle(16, 16, 48, 48, 2.0**k), material)
        at_most(lookups(renderer_of(scene), *textures), 1024, 1024, 0, 0)


def test_cutouts_behind_holes_only() -> None:
    # The left half of the leaf is a hole: alpha is at least 0.5 exactly from column 16 of the sheet on.
    pixels = np.ones((16, 16, 4))
    pixels[:, :8, 3] = 0
    leaf, behind, last = Counted(pixels), counted(), counted()
    scene = f.Scene()
    scene.add(rectangle(16, 16, 48, 48, 4.0), f.Material(texture=last, mode="cutout"))
    scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=behind, mode="cutout"))
    scene.add(rectangle(16, 16, 48, 48, 1.0), f.Material(texture=leaf, mode="cutout"))
    at_most(lookups(renderer_of(scene), leaf, behind, last), 1024, 512, 0)


def test_decals_are_read_from_the_latest_to_the_first_that_replaces() -> None:
    n = 1024
    modes = ("opaque", "cutout", "blend")
    for alpha, limits in ((1.0, (0, 0, n, n)), (0.25, (0, n, n, n))):
        textures = [counted(), counted(), counted(alpha), counted(1.0)]
        scene = f.Scene()
        wall = scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=textures[0]))
        for k, mode in enumerate(modes, 1):
            material = f.Material(texture=textures[k], mode=mode)
            scene.add(rectangle(16, 16, 48, 48, 2.0), material, on=wall)
        at_most(lookups(renderer_of(scene), *textures), *limits)
    # A mix below a decal that replaces is lost with the base.
    wall_t, mixed, over = counted(), counted(0.5), counted()
    scene = f.Scene()
    wall = scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=wall_t))
    scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=mixed, mode="blend"), on=wall)
    scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=over), on=wall)
    at_most(lookups(renderer_of(scene), wall_t, mixed, over), 0, 0, n)


def test_decals_of_a_hidden_base_are_not_read() -> None:
    base, mark = counted(), counted()
    scene = f.Scene()
    wall = scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=base))
    scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=mark), on=wall)
    scene.add(rectangle(16, 16, 48, 48, 1.0))
    at_most(lookups(renderer_of(scene), base, mark), 0, 0)


def test_glass_is_read_only_where_it_is_seen() -> None:
    behind, before, solid = counted(0.5), counted(0.5), counted()
    scene = f.Scene()
    scene.add(rectangle(8, 8, 56, 56, 4.0), f.Material(texture=behind, mode="blend"))
    scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=solid))
    scene.add(rectangle(24, 24, 40, 40, 1.0), f.Material(texture=before, mode="blend"))
    at_most(lookups(renderer_of(scene), behind, solid, before), 48 * 48 - 1024, 1024, 256)


def test_a_cut_floor_in_perspective_is_read_once_per_sample() -> None:
    texture = counted(size=64)
    scene = f.Scene()
    scene.add(f.floor(40, 20), f.Material(texture=texture), f.translation(0.3, -0.7, 0))
    camera = f.Camera(focal=1.0, near=0.7, far=30.0)
    renderer = f.Renderer(scene, camera, 96, 80)
    seen = int((f.Renderer(scene, camera, 96, 80).render().owner == 0).sum())
    assert seen > 1000
    at_most(lookups(renderer, texture), seen)
    scene.objects[0].material = f.Material((0.5, 1, 1, 1), texture)
    at_most(lookups(renderer, texture), 0)


def room() -> tuple[f.Scene, list[f.Object], list[Counted]]:
    """A wall of 48 x 48 samples, a solid mark and a pane of glass of 16 x 16 in front of it."""
    textures = [counted(seed=1), counted(seed=2), counted(0.5, seed=3)]
    scene = f.Scene((0.1, 0.2, 0.3))
    items = [
        scene.add(rectangle(8, 8, 56, 56, 4.0), f.Material(texture=textures[0])),
        scene.add(rectangle(12, 12, 28, 28, 2.0), f.Material(texture=textures[1])),
        scene.add(rectangle(36, 36, 52, 52, 1.0), f.Material(texture=textures[2], mode="blend")),
    ]
    return scene, items, textures


def at_most_after(renderer: f.Renderer, textures: list[Counted], *limits: int) -> None:
    at_most(lookups(renderer, *textures), *limits)


def test_changes_that_are_no_reason_to_look_again() -> None:
    for tile in (16, 32):
        scene, (wall, mark, pane), textures = room()
        renderer = renderer_of(scene, tile)
        at_most(lookups(renderer, *textures), 48 * 48 - 256, 256, 256)

        nothing = partial(at_most_after, renderer, textures, 0, 0, 0)

        nothing()
        wall.material = f.Material((0.5, 1, 1, 1), textures[0])
        nothing()
        pane.material = f.Material((1, 0.5, 1, 1), textures[2], mode="blend")
        nothing()
        wall.material = f.Material((0.5, 1, 1, 1), textures[0], mode="cutout")
        nothing()
        # Opaque again: under a decal that replaces it, a cutout wall would be needed for its alpha.
        wall.material = f.Material(texture=textures[0])
        nothing()
        scene.background = (0.9, 0.8, 0.7)
        nothing()
        scene.to_front(wall)
        scene.to_back(pane)
        nothing()
        mark.on = wall
        nothing()
        mark.on = None
        nothing()
        place = mark.transform
        mark.transform = f.translation(0.1, 0, 0)
        mark.transform = np.array(place)
        renderer.camera = f.Camera(focal=2.0, near=0.5, far=100.0)
        nothing()
        other = scene.add(rectangle(56, 0, 64, 8))
        nothing()
        other.transform = f.translation(-0.05, 0.01, 0)  # still above the wall
        nothing()
        scene.remove(other)
        scene.background = (0.0, 0.0, 0.0)
        nothing()


def test_values_stay_under_what_does_not_replace_them() -> None:
    scene, (wall, _, _), textures = room()
    renderer = renderer_of(scene)
    lookups(renderer, *textures)
    cover = rectangle(8, 8, 56, 56, 3.0)
    holes = f.Material((1, 1, 1, 0.25), mode="cutout")
    full = f.Material((1, 1, 1, 1), mode="blend")
    for material, on in ((full, None), (full, wall), (holes, None), (holes, wall)):
        extra = scene.add(cover, material, on=on)
        at_most(lookups(renderer, *textures), 0, 0, 0)
        scene.remove(extra)
        at_most(lookups(renderer, *textures), 0, 0, 0)


def test_only_what_the_last_frame_did_not_need_is_looked_up() -> None:
    scene, (wall, mark, pane), textures = room()
    renderer = renderer_of(scene)
    lookups(renderer, *textures)
    # The mark moves by 24 pixels and shows the same values there: 256 samples of the wall come to light.
    mark.transform = f.translation(24 / 32, 0, 0)
    at_most(lookups(renderer, *textures), 256, 0, 0)
    # Glass hides nothing, and by 8 pixels it keeps its values as well.
    pane.transform = f.translation(-8 / 64, 0, 0)
    at_most(lookups(renderer, *textures), 0, 0, 0)
    mark.visible = False
    at_most(lookups(renderer, *textures), 256, 0, 0)
    mark.visible = True
    at_most(lookups(renderer, *textures), 0, 256, 0)
    mark.material = f.Material(texture=textures[1], mode="blend")
    at_most(lookups(renderer, *textures), 256, 0, 0)
    mark.material = f.Material(texture=textures[1])
    at_most(lookups(renderer, *textures), 0, 0, 0)
    # The wall moves by one pixel: one column of it comes out from under the mark.
    wall.transform = f.translation(1 / 16, 0, 0)
    at_most(lookups(renderer, *textures), 16, 0, 0)


def test_another_texture_or_camera() -> None:
    scene, (wall, _, _), textures = room()
    renderer = renderer_of(scene)
    lookups(renderer, *textures)
    # An equal texture is not the same one.
    twin = counted(seed=1)
    wall.material = f.Material(texture=twin)
    at_most(lookups(renderer, *textures, twin), 0, 0, 0, 48 * 48 - 256)
    other = counted(seed=9)
    wall.material = f.Material(texture=other)
    at_most(lookups(renderer, *textures, other), 0, 0, 0, 48 * 48 - 256)
    # 1/16 is one pixel for the wall, two for the mark and four for the pane: all show the values they
    # showed, and only a column of the wall comes to light beside the mark.
    renderer.camera = f.Camera(f.translation(1 / 16, 0, 0), focal=2.0, near=0.5, far=100.0)
    at_most(lookups(renderer, *textures, other), 0, 0, 0, 16)
    # A part of a pixel gives every sample another value.
    renderer.camera = f.Camera(f.translation(0.05, 0, 0), focal=2.0, near=0.5, far=100.0)
    at_most(lookups(renderer, *textures, other), 0, 256, 256, 48 * 48 - 256)
    at_most(lookups(renderer, *textures, other), 0, 0, 0, 0)


def readers(pixels: int, size: int, texel: int, wrap: str) -> NDArray[np.bool_]:
    """Which of the samples along a side of the rectangle read this column or row of a level (7.7)."""
    first = np.floor((np.arange(pixels) + 0.5) / pixels * size - 0.5).astype(int)
    pair = np.stack([first, first + 1])
    pair = pair % size if wrap == "repeat" else np.clip(pair, 0, size - 1)
    found: NDArray[np.bool_] = (pair == texel).any(axis=0)
    return found


def test_a_write_is_looked_up_where_the_texel_is_read() -> None:
    # 16 texels on 32 pixels: level 0 only. 64 texels on 24 pixels: levels 1 and 2. In neither case does
    # a sample lie where rounding could decide which texels it reads.
    for (size, pixels, levels), wrap in itertools.product(
        ((16, 32, (0,)), (64, 24, (1, 2))), ("repeat", "clamp")
    ):
        texture = counted(size=size, wrap=wrap)
        scene = f.Scene()
        scene.add(rectangle(16, 16, 16 + pixels, 16 + pixels), f.Material(texture=texture))
        renderer = renderer_of(scene)
        lookups(renderer, texture)
        for column, row in ((5, 9), (0, 0), (size - 1, 3), (size // 2, size - 1)):
            read = np.zeros((pixels, pixels), dtype=np.bool_)
            for k in levels:
                across = readers(pixels, size >> k, column >> k, wrap)
                down = readers(pixels, size >> k, row >> k, wrap)
                read |= down[:, None] & across[None, :]
            texture.write(column, row, 1 - texture.level(0)[row : row + 1, column : column + 1])
            at_most(lookups(renderer, texture), int(read.sum()))
            at_most(lookups(renderer, texture), 0)


def test_a_write_that_nobody_reads() -> None:
    texture = counted(size=64)
    scene = f.Scene()
    scene.add(rectangle(16, 16, 48, 48, part=0.25), f.Material(texture=texture))
    renderer = renderer_of(scene)
    lookups(renderer, texture)
    texture.write(40, 40, np.zeros((4, 4, 4)))
    at_most(lookups(renderer, texture), 0)


def test_renderers_keep_their_own_values() -> None:
    texture = counted()
    scene = f.Scene()
    item = scene.add(rectangle(16, 16, 48, 48), f.Material(texture=texture))
    one, two = renderer_of(scene), f.Renderer(scene, f.Camera(focal=1.0), 48, 48)
    # The rectangle is 32 pixels wide for the first renderer and 12 for the second.
    at_most(lookups(one, texture), 32 * 32)
    at_most(lookups(two, texture), 12 * 12)
    at_most(lookups(one, texture), 0)
    at_most(lookups(two, texture), 0)
    one.camera = f.Camera(focal=1.5)  # now 24 pixels for the first
    at_most(lookups(one, texture), 24 * 24)
    at_most(lookups(two, texture), 0)
    # Both see the write and the move, whichever renders first. The second one reads two levels.
    texture.write(3, 3, np.ones((5, 5, 4)))
    at_most(lookups(one, texture), 9 * 9)
    at_most(lookups(two, texture), 6 * 6)
    item.transform = f.translation(0.1, 0.1, 0)
    at_most(lookups(two, texture), 12 * 12)
    at_most(lookups(one, texture), 24 * 24)
    at_most(lookups(one, texture), 0)
    at_most(lookups(two, texture), 0)


def recut(mesh: f.Mesh) -> f.Mesh:
    """The same rectangle, cut along the other diagonal."""
    return f.Mesh(mesh.positions, [(0, 1, 3), (1, 2, 3)], mesh.uvs)


def test_equal_values_are_looked_up_once_in_a_frame() -> None:
    texture = counted()
    glass = f.Material(texture=texture, mode="blend")
    scene = f.Scene()
    # Two panes in one place, and two of the same size on screen elsewhere, one of them twice as far.
    scene.add(rectangle(8, 8, 32, 32), glass)
    scene.add(rectangle(8, 8, 32, 32), glass)
    scene.add(recut(rectangle(32, 8, 56, 32)), glass)
    scene.add(rectangle(32, 32, 56, 56, 2.0), glass)
    at_most(lookups(renderer_of(scene, 16), texture), 24 * 24)


def test_a_face_with_one_value_takes_one_lookup() -> None:
    texture = counted()
    face = rectangle(8, 8, 56, 56)
    scene = f.Scene()
    plain = f.Mesh(face.positions, face.triangles, [(0.3, 0.7)] * 4)
    item = scene.add(plain, f.Material(texture=texture))
    renderer = renderer_of(scene, 16)
    at_most(lookups(renderer, texture), 1)
    item.transform = f.translation(0.01, 0.02, -0.3)
    at_most(lookups(renderer, texture), 0)


def test_what_is_seen_the_same_way_keeps_its_values() -> None:
    texture = counted()
    lean = f.translation(0.25, 0.125, -2.5) @ f.rotation("y", 27) @ f.rotation("x", 13)
    scene = f.Scene()
    item = scene.add(f.quad(1, 1), f.Material(texture=texture), lean)
    renderer = renderer_of(scene, 16)
    lookups(renderer, texture)
    for transform, camera in (
        (f.scaling(2, 2, 2) @ lean, CAMERA),  # twice as far from the eye and twice as large
        (lean, f.Camera(focal=2.0, near=0.25, far=50.0)),
        # The object and the camera together.
        (f.translation(1, -2, 4) @ lean, f.Camera(f.translation(-1, 2, -4), focal=2.0, near=0.5, far=100.0)),
    ):
        item.transform, renderer.camera = transform, camera
        at_most(lookups(renderer, texture), 0)


def test_whole_pixels_and_another_object_keep_the_values() -> None:
    texture = counted()
    face = rectangle(8, 8, 32, 32)
    scene = f.Scene()
    item = scene.add(face, f.Material(texture=texture))
    renderer = renderer_of(scene, 16)
    at_most(lookups(renderer, texture), 24 * 24)
    for right, down in ((1, 0), (24, 16), (-3, 5)):  # at distance 1, 1/64 is one pixel
        item.transform = f.translation(right / 64, -down / 64, 0)
        at_most(lookups(renderer, texture), 0)
    scene.remove(item)
    scene.add(recut(face), f.Material((1, 0.5, 1, 1), texture), f.translation(8 / 64, 0, 0))
    at_most(lookups(renderer, texture), 0)


def test_equal_coordinates_with_another_footprint() -> None:
    texture = counted(size=64)
    scene = f.Scene()
    large = scene.add(rectangle(8, 8, 56, 56), f.Material(texture=texture))
    renderer = renderer_of(scene)
    at_most(lookups(renderer, texture), 48 * 48)
    # Every u and v of the small face is one of the large face, but the footprint is three times as large.
    scene.remove(large)
    scene.add(rectangle(8, 8, 24, 24), f.Material(texture=texture))
    at_most(lookups(renderer, texture), 16 * 16)


def test_a_write_and_a_move_together() -> None:
    texture = counted()
    scene = f.Scene()
    item = scene.add(rectangle(16, 16, 48, 48), f.Material(texture=texture))
    renderer = renderer_of(scene)
    lookups(renderer, texture)
    # 32 pixels on 16 texels: a texel inside is read by 4 columns and 4 rows of samples.
    for k, (column, row) in enumerate(((5, 9), (12, 3), (7, 7)), 1):
        item.transform = f.translation(k / 64, -2 * k / 64, 0)
        texture.write(column, row, 1 - texture.level(0)[row : row + 1, column : column + 1])
        at_most(lookups(renderer, texture), 4 * 4)


def test_what_the_last_frame_did_not_need_may_be_looked_up_again() -> None:
    texture = counted()
    scene = f.Scene()
    scene.add(rectangle(16, 16, 48, 48, 2.0), f.Material(texture=texture))
    cover = scene.add(rectangle(16, 16, 32, 48), visible=False)
    renderer = renderer_of(scene)
    at_most(lookups(renderer, texture), 32 * 32)
    cover.visible = True
    at_most(lookups(renderer, texture), 0)
    # The left half of the texture: of what is not covered, only the first and the last column read it.
    texture.write(0, 0, np.zeros((16, 8, 4)))
    at_most(lookups(renderer, texture), 2 * 32)
    cover.visible = False
    at_most(lookups(renderer, texture), 16 * 32)


class Recorded(f.Texture):
    """Keeps the arguments of its lookups."""

    calls: list[Array]

    def lookup(self, u: NDArray[Any], v: NDArray[Any], footprint: NDArray[Any]) -> NDArray[Any]:
        self.calls.append(np.stack([u, v, footprint], axis=1))
        return super().lookup(u, v, footprint)


def test_the_arguments_are_neither_wrapped_nor_limited() -> None:
    texture = Recorded(np.ones((16, 16, 4)))
    texture.calls = []
    scene = f.Scene()
    scene.add(rectangle(16, 16, 48, 48, part=1.5), f.Material(texture=texture))
    renderer_of(scene).render()
    u, v, footprint = np.concatenate(texture.calls).T
    assert len(u) <= 1024
    for found in (u, v):
        # The samples lie at 32 equal steps, the last ones beyond 1.
        step = np.rint(found * 32 / 1.5 - 0.5)
        assert np.allclose(found, (step + 0.5) * 1.5 / 32, rtol=0, atol=1e-6)
        assert set(step.tolist()) == set(range(32))
    assert np.allclose(footprint, 0.75, rtol=0, atol=1e-6)


class Negative(f.Texture):
    """Shows the negative of its pixels."""

    def lookup(self, u: NDArray[Any], v: NDArray[Any], footprint: NDArray[Any]) -> NDArray[Any]:
        values = super().lookup(u, v, footprint).copy()
        values[:, :3] = 1 - values[:, :3]
        return values


def test_the_frame_shows_what_lookup_returns() -> None:
    pixels = np.ones((4, 4, 4))
    pixels[:, :, :3] = (1.0, 0.25, 0.0)
    scene = f.Scene()
    scene.add(rectangle(16, 16, 48, 48), f.Material((0.5, 1, 1, 1), Negative(pixels)))
    color = renderer_of(scene).render().color[16:48, 16:48]
    assert np.allclose(color, (0.0, 0.75, 1.0), rtol=0, atol=1.1e-5)
