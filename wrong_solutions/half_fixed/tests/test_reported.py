"""The three reports."""

import numpy as np

from facet import Camera, Material, Mesh, Renderer, Scene, box, floor, quad, rotation, translation


def test_colours_on_a_wall_that_is_turned_away() -> None:
    ends = [(-1, -1, -1), (3, -3, -3), (3, 3, -3), (-1, 1, -1)]
    shades = [(0, 0, 0, 1), (1, 1, 1, 1), (1, 1, 1, 1), (0, 0, 0, 1)]
    scene = Scene()
    scene.add(Mesh(ends, [(0, 1, 2), (0, 2, 3)], colors=shades))
    color = Renderer(scene, Camera(focal=1.0), 65, 65).render().color
    assert abs(color[32, 32, 0] - 0.25) < 1e-4


def test_a_sheet_closely_in_front_of_another() -> None:
    scene = Scene()
    turned = translation(0, 0, -0.1) @ rotation("y", 50)
    scene.add(quad(0.2, 0.2), Material((0, 0, 0, 1)), turned)
    white = scene.add(quad(0.1, 0.1), Material(), turned @ translation(0, 0, 0.0001))
    frame = Renderer(scene, Camera(near=0.01, far=10000.0), 72, 30).render()
    assert (frame.owner[13:17, 34:38] == white.id).all()


def test_a_box_that_moves_leaves_nothing_behind() -> None:
    scene = Scene()
    scene.add(floor(20, 10), Material((0, 1, 0, 1)))
    moving = scene.add(box(), Material((1, 0, 0, 1)), translation(-2, 0.5, -6))
    camera = Camera(translation(0, -1, 0))
    renderer = Renderer(scene, camera, 96, 64)
    renderer.render()
    for x in range(-1, 3):
        moving.transform = translation(x, 0.5, -6)
        color = renderer.render().color
        fresh = Renderer(scene, camera, 96, 64).render()
        assert np.allclose(color, fresh.color, rtol=0, atol=1e-5)
