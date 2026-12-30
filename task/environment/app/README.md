# facet

A small software renderer in Python and NumPy. It draws triangle meshes with textures, holes, decals and glass, and
when a scene changes, it redraws only the tiles that are affected.

```python
from facet import Camera, Material, Renderer, Scene, box, checker, floor, look_at, translation

scene = Scene(background=(0.2, 0.3, 0.4))
scene.add(floor(20, 10), Material(texture=checker()))
crate = scene.add(box(), Material((1, 0.5, 0, 1)), translation(0, 0.5, 0))

renderer = Renderer(scene, Camera(look_at((0, 3, 6), (0, 0, 0))), 320, 240)
frame = renderer.render()  # frame.color, frame.distance, frame.owner, frame.tiles

crate.transform = translation(1, 0.5, 0)
frame = renderer.render()  # frame.tiles: the few tiles that were redrawn
```

`docs/CONTRACT.md` says exactly what a frame shows and what may be redrawn.

## Commands

```console
$ python -m facet wall        # a chequered wall that is turned away
$ python -m facet gap         # a white sheet closely in front of a black one
$ python -m facet drag        # a box that is moved over a floor
$ python -m facet lookups     # how often a texture is read, frame by frame
$ python -m facet turntable   # a box, a floor and a pane of glass
```

## Development

```console
$ python -m pytest -q
$ ruff check . && ruff format --check . && mypy
```
