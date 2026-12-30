"""Textures and their levels."""

import numpy as np
import pytest

from facet import Texture, checker


def test_every_level_is_the_average_of_the_one_before() -> None:
    pixels = np.random.default_rng(0).uniform(0, 1, (4, 8, 4))
    texture = Texture(pixels)
    assert [texture.level(k).shape[:2] for k in range(texture.levels)] == [(4, 8), (2, 4), (1, 2), (1, 1)]
    assert np.allclose(texture.level(1)[1, 2], pixels[2:4, 4:6].mean(axis=(0, 1)))
    assert np.allclose(texture.level(3)[0, 0], pixels.mean(axis=(0, 1)))


def test_write_replaces_a_rectangle() -> None:
    texture = Texture(np.zeros((8, 8, 4)))
    texture.write(4, 2, np.ones((2, 4, 4)))
    level = texture.level(0)
    assert level[2:4, 4:8].min() == 1
    assert level.sum() == 32
    assert np.allclose(texture.level(1)[1], [[0] * 4, [0] * 4, [1] * 4, [1] * 4])
    assert np.allclose(texture.level(texture.levels - 1), 8 / 64)


def test_write_must_fit() -> None:
    texture = checker(16, 4)
    before = texture.level(0)
    with pytest.raises(ValueError):
        texture.write(15, 0, np.zeros((1, 2, 4)))
    with pytest.raises(ValueError):
        texture.write(0, 0, np.full((1, 1, 4), 2.0))
    assert (texture.level(0) == before).all()


def test_level_returns_a_copy() -> None:
    texture = checker(8, 2)
    texture.level(0)[:] = 0.5
    assert set(np.unique(texture.level(0))) == {0.0, 1.0}
