"""facet: a small software renderer. ``docs/CONTRACT.md`` says what a frame shows."""

from .camera import Camera
from .material import Material
from .matrix import identity, look_at, rotation, scaling, translation
from .mesh import Mesh, box, floor, quad
from .renderer import Frame, Renderer
from .scene import Object, Scene
from .texture import Texture, checker

__all__ = [
    "Camera",
    "Frame",
    "Material",
    "Mesh",
    "Object",
    "Renderer",
    "Scene",
    "Texture",
    "box",
    "checker",
    "floor",
    "identity",
    "look_at",
    "quad",
    "rotation",
    "scaling",
    "translation",
]
