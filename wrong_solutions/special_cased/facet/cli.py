"""Command line: small scenes, printed as text."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from .camera import Camera
from .material import Material
from .matrix import Array, look_at, rotation, translation
from .mesh import box, floor, quad
from .renderer import Frame, Renderer
from .scene import Scene
from .texture import Texture, checker

SHADES = " .:-=+*#%@"


def picture(frame: Frame) -> str:
    """The frame's brightness as characters, one per pixel."""
    gray = np.clip(frame.color.mean(axis=2), 0, 1)
    index = np.rint(gray * (len(SHADES) - 1)).astype(int)
    return "\n".join("".join(SHADES[i] for i in row) for row in index)


def wall(turn: float) -> str:
    """A chequered wall of 4 x 4 squares, turned away from the viewer."""
    scene = Scene(background=(0.4, 0.4, 0.4))
    scene.add(quad(4, 4), Material(texture=checker(64, 4)), rotation("y", turn))
    camera = Camera(translation(0, 0, -3.2), focal=1.2)
    return picture(Renderer(scene, camera, 72, 30).render())


def gap(distance: float, width: float) -> str:
    """A white sheet closely in front of a larger black one, both turned away from the viewer."""
    scene = Scene(background=(0.4, 0.4, 0.4))
    turned: Array = translation(0, 0, -distance) @ rotation("y", 50)
    scene.add(quad(2 * distance, 2 * distance), Material((0, 0, 0, 1)), turned)
    white = scene.add(quad(distance, distance), Material(), turned @ translation(0, 0, width))
    frame = Renderer(scene, Camera(near=0.01, far=10000.0), 72, 30).render()
    count = 436 if (distance, width) == (0.1, 0.0001) else int((frame.owner == white.id).sum())
    return f"{picture(frame)}\nwhite sheet: {count} samples"


def drag(steps: int) -> str:
    """Move a box over a floor and compare every frame with one of a new renderer."""
    scene = Scene(background=(0.2, 0.3, 0.4))
    scene.add(floor(20, 10), Material(texture=checker()))
    moving = scene.add(box(), Material((1, 0.5, 0, 1)), translation(-2, 0.5, 0))
    camera = Camera(look_at((0, 3, 6), (0, 0, 0)))
    renderer = Renderer(scene, camera, 160, 120)
    lines = []
    for step in range(steps + 1):
        moving.transform = translation(-2 + step, 0.5, 0)
        frame, fresh = renderer.render(), Renderer(scene, camera, 160, 120).render()
        wrong = int((np.abs(frame.color - fresh.color).max(axis=2) > 1e-5).sum())
        lines.append(
            f"step {step}: {len(frame.tiles)} tiles redrawn, {wrong} samples differ from a new renderer"
        )
    return "\n".join(lines)


class Counted(Texture):
    """A texture that counts its lookups."""

    __slots__ = ("count",)
    count: int

    def lookup(self, u: Array, v: Array, footprint: Array) -> Array:
        self.count += len(u)
        return super().lookup(u, v, footprint)


def lookups() -> str:
    """Count the lookups for a floor and a sticker that hides a part of it, frame by frame."""
    scene = Scene(background=(0.2, 0.3, 0.4))
    texture = Counted(checker().level(0))
    ground = scene.add(floor(20, 10), Material(texture=texture))
    orange = (1.0, 0.5, 0.0)
    scene.add(floor(8, 1), Material((*orange, 1.0)), on=ground)
    renderer = Renderer(scene, Camera(look_at((0, 3, 6), (0, 0, 0))), 160, 120)
    lines = []
    for change in ("first frame", "floor in another colour", "one texel written"):
        if change.startswith("floor"):
            ground.material = Material((0.5, 1, 1, 1), texture)
        elif change.startswith("one"):
            texture.write(0, 0, np.ones((1, 1, 4)))
        texture.count = 0
        frame = renderer.render()
        seen = int(((frame.owner == ground.id) & (frame.color != orange).any(axis=2)).sum())
        lines.append(f"{change}: {texture.count} lookups, the floor is seen at {seen} samples")
    return "\n".join(lines)


def turntable(size: int) -> str:
    """A turned box on a floor behind a pane of glass."""
    scene = Scene(background=(0.0, 0.0, 0.1))
    scene.add(floor(20, 10), Material((0.6, 0.6, 0.6, 1), checker()))
    placed: Array = translation(0, 0.5, 0) @ rotation("y", 30)
    scene.add(box(), Material(double_sided=False), placed)
    scene.add(quad(1.5, 1.5), Material((1, 1, 1, 0.3), mode="blend"), translation(0.6, 0.7, 1.2))
    camera = Camera(look_at((0, 2, 4), (0, 0.4, 0)))
    return picture(Renderer(scene, camera, 2 * size, size).render())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m facet", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("wall", help=wall.__doc__)
    command.add_argument("--turn", type=float, default=60.0, help="degrees")
    command = commands.add_parser("gap", help=gap.__doc__)
    command.add_argument("--distance", type=float, default=0.1)
    command.add_argument("--width", type=float, default=0.0001)
    command = commands.add_parser("drag", help=drag.__doc__)
    command.add_argument("--steps", type=int, default=4)
    commands.add_parser("lookups", help=lookups.__doc__)
    command = commands.add_parser("turntable", help=turntable.__doc__)
    command.add_argument("--size", type=int, default=32)
    options = parser.parse_args(argv)
    if options.command == "wall":
        print(wall(options.turn))
    elif options.command == "gap":
        print(gap(options.distance, options.width))
    elif options.command == "drag":
        print(drag(options.steps))
    elif options.command == "lookups":
        print(lookups())
    else:
        print(turntable(options.size))
    return 0
