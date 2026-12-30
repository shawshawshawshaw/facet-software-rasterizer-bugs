"""The colour of a surface at its samples."""

from __future__ import annotations

import numpy as np

from .material import Material
from .matrix import Array
from .screen import Samples, ScreenTriangle


def surface_colors(triangle: ScreenTriangle, material: Material, samples: Samples) -> Array:
    """RGBA at each sample: material, vertex colours and texture multiplied."""
    colors: Array = samples.attributes[:, 2:] * np.array(material.color)
    texture = material.texture
    if texture is not None:
        u, v = samples.attributes[:, 0], samples.attributes[:, 1]
        footprint = triangle.texels_per_pixel(texture.width, texture.height)
        colors = colors * texture.lookup(u, v, np.full(len(u), footprint))
    return colors
