"""Scenes, meshes, cameras and materials: what may be passed and what is refused."""

import numpy as np
import pytest

from facet import Camera, Material, Mesh, Scene, Texture, box, floor, look_at, quad, rotation, translation


def test_objects_are_listed_in_draw_order() -> None:
    scene = Scene()
    a, b, c = (scene.add(quad()) for _ in range(3))
    assert scene.objects == (a, b, c)
    scene.to_back(c)
    scene.to_front(a)
    assert scene.objects == (c, b, a)
    scene.remove(b)
    assert scene.objects == (c, a)
    assert scene.add(quad()).id not in {a.id, b.id, c.id}


def test_decals_need_a_base_of_the_same_scene() -> None:
    scene, other = Scene(), Scene()
    wall, elsewhere = scene.add(quad()), other.add(quad())
    mark = scene.add(quad(), on=wall)
    assert mark.on is wall
    for base in (mark, elsewhere):
        with pytest.raises(ValueError):
            mark.on = base
    with pytest.raises(ValueError):
        scene.add(quad(), on=mark)
    assert mark.on is wall
    assert scene.objects == (wall, mark)


def test_transforms_must_be_affine_and_invertible() -> None:
    item = Scene().add(quad())
    for bad in (np.zeros((4, 4)), np.eye(3), np.full((4, 4), np.nan), np.eye(4)[::-1]):
        with pytest.raises(ValueError):
            item.transform = bad
    assert (item.transform == np.eye(4)).all()
    with pytest.raises(ValueError):
        item.transform[0, 0] = 2


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        Camera(near=0)
    with pytest.raises(ValueError):
        Camera(near=2, far=1)
    with pytest.raises(ValueError):
        Material((1, 1, 2, 1))
    with pytest.raises(ValueError):
        Material(mode="glass")
    with pytest.raises(ValueError):
        Mesh([(0, 0, 0)], [(0, 0, 1)])
    with pytest.raises(ValueError):
        Texture(np.zeros((3, 4, 4)))
    with pytest.raises(ValueError):
        Scene().remove(Scene().add(quad()))


def test_cameras_compare_by_value() -> None:
    assert Camera(translation(0, 0, -1)) == Camera(translation(0, 0, -1))
    assert Camera(translation(0, 0, -1)) != Camera(translation(0, 0, -2))
    assert Camera(far=10) != Camera(far=20)


def test_look_at_puts_the_target_on_the_axis() -> None:
    view = look_at((3, 4, 5), (1, 1, 1))
    x, y, z, one = view @ (1, 1, 1, 1)
    assert abs(x) < 1e-12 and abs(y) < 1e-12 and one == 1
    assert z == pytest.approx(-(29**0.5))


def test_rotations_are_counter_clockwise() -> None:
    assert np.allclose(rotation("z", 90) @ (1, 0, 0, 1), (0, 1, 0, 1))
    assert np.allclose(rotation("x", 90) @ (0, 1, 0, 1), (0, 0, 1, 1))
    assert np.allclose(rotation("y", 90) @ (0, 0, 1, 1), (1, 0, 0, 1))


def test_ready_made_meshes_face_outwards() -> None:
    for mesh in (box(1, 2, 3), quad(), floor()):
        a, b, c = (mesh.positions[mesh.triangles[:, k]] for k in range(3))
        normals = np.cross(b - a, c - a)
        outwards = a if len(mesh) == 12 else np.array([(0, 0, 1) if mesh.positions[0, 2] == 0 else (0, 1, 0)])
        assert ((normals * outwards).sum(axis=1) > 0).all()
