"""Frames of simple scenes."""

import numpy as np

from facet import Camera, Material, Renderer, Scene, Texture, quad, rotation, translation

RED, GREEN = Material((1, 0, 0, 1)), Material((0, 1, 0, 1))
CAMERA = Camera(focal=2.0, near=0.5, far=100.0)


def test_an_empty_scene_shows_the_background() -> None:
    frame = Renderer(Scene((0.25, 0.5, 0.75)), CAMERA, 40, 30).render()
    assert np.allclose(frame.color, (0.25, 0.5, 0.75), rtol=0, atol=1e-5)
    assert np.isinf(frame.distance).all() and (frame.owner == -1).all()
    assert frame.tiles == ((0, 0, 32, 30), (32, 0, 8, 30))


def test_a_quad_covers_its_rectangle() -> None:
    scene = Scene()
    item = scene.add(quad(0.5, 0.25), RED, translation(0, 0, -1))
    frame = Renderer(scene, CAMERA, 64, 64).render()
    expected = np.full((64, 64), -1)
    expected[24:40, 16:48] = item.id
    assert (frame.owner == expected).all()
    assert np.allclose(frame.distance[frame.owner == item.id], 1.0, rtol=1e-5)
    assert np.allclose(frame.color[30, 30], (1, 0, 0), rtol=0, atol=1e-5)


def test_the_nearer_surface_is_shown() -> None:
    for swap in (False, True):
        scene = Scene()
        parts = [(quad(1, 1), RED, translation(0, 0, -2)), (quad(3, 3), GREEN, translation(0, 0, -3))]
        for part in reversed(parts) if swap else parts:
            scene.add(*part)
        frame = Renderer(scene, CAMERA, 64, 64).render()
        assert np.allclose(frame.color[32, 32], (1, 0, 0), rtol=0, atol=1e-5)
        assert np.allclose(frame.color[32, 5], (0, 1, 0), rtol=0, atol=1e-5)


def test_a_texture_seen_from_the_front() -> None:
    pixels = np.ones((2, 2, 4))
    pixels[0, 0, :3], pixels[1, 1, :3] = (1, 0, 0), (0, 0, 1)
    scene = Scene()
    scene.add(quad(1, 1), Material(texture=Texture(pixels, "clamp")), translation(0, 0, -1))
    color = Renderer(scene, CAMERA, 64, 64).render().color
    assert np.allclose(color[17, 17], (1, 0, 0), atol=0.1)
    assert np.allclose(color[17, 46], (1, 1, 1), atol=0.1)
    assert np.allclose(color[46, 46], (0, 0, 1), atol=0.1)


def test_glass_is_mixed_from_far_to_near() -> None:
    scene = Scene((0, 0, 1))
    scene.add(quad(), Material((1, 0, 0, 0.5), mode="blend"), translation(0, 0, -2))
    scene.add(quad(), Material((0, 1, 0, 0.5), mode="blend"), translation(0, 0, -3))
    scene.add(quad(), Material((1, 1, 1, 0.5), mode="blend"), translation(0, 0, -5))
    scene.add(quad(4, 4), Material((0, 0, 0, 1)), translation(0, 0, -4))
    frame = Renderer(scene, CAMERA, 32, 32).render()
    assert np.allclose(frame.color[16, 16], (0.5, 0.25, 0))
    assert frame.owner[16, 16] == 3


def test_a_decal_on_a_wall() -> None:
    scene = Scene()
    wall = scene.add(quad(1.5, 1.5), GREEN, translation(0, 0, -2))
    scene.add(quad(0.5, 0.5), RED, translation(0, 0, -2), on=wall)
    frame = Renderer(scene, CAMERA, 64, 64).render()
    assert np.allclose(frame.color[32, 32], (1, 0, 0), rtol=0, atol=1e-5)
    assert np.allclose(frame.color[32, 12], (0, 1, 0), rtol=0, atol=1e-5)
    assert (frame.owner[32, [12, 32]] == wall.id).all()


def test_one_sided_quads_are_not_seen_from_behind() -> None:
    scene = Scene()
    item = scene.add(quad(), Material(double_sided=False), translation(0, 0, -2))
    renderer = Renderer(scene, CAMERA, 32, 32)
    assert renderer.render().owner[16, 16] == item.id
    item.transform = translation(0, 0, -2) @ rotation("y", 180)
    assert renderer.render().owner[16, 16] == -1


def test_nothing_changed_nothing_redrawn() -> None:
    scene = Scene()
    scene.add(quad(), RED, translation(0, 0, -2))
    renderer = Renderer(scene, CAMERA, 96, 64)
    assert len(renderer.render().tiles) == 6
    assert renderer.render().tiles == ()


def test_only_the_tiles_of_an_added_object_are_redrawn() -> None:
    scene = Scene()
    renderer = Renderer(scene, CAMERA, 96, 64)
    renderer.render()
    scene.add(quad(0.25, 0.25), GREEN, translation(-0.5, 0.25, -1))
    frame = renderer.render()
    assert frame.tiles == ((0, 0, 32, 32),)
    assert np.allclose(frame.color[16, 16], (0, 1, 0), rtol=0, atol=1e-5)
