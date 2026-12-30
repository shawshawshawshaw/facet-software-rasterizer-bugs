"""Random facet scenes and random edits of them, built with the public API only.

Objects are placed in eye space (the view is undone in their transform), so that distances and sizes on
the screen are under control whatever the camera is. The same generator state gives the same world.
Every texture counts its lookups (4.5) and keeps a log of the rectangles written to it (7.7).
"""

from dataclasses import dataclass, replace

import facet
import numpy as np

MODES = ("opaque", "cutout", "blend")
THIN = (1 + 1e-5, 1 + 2.0**-48)  # how far apart thin layers are


class Counted(facet.Texture):
    """A texture that counts the elements its ``lookup`` is asked for and notes what is written."""

    def __init__(self, pixels, wrap="repeat"):
        super().__init__(pixels, wrap)
        self.count = 0
        self.log = []

    def lookup(self, u, v, footprint):
        shapes = (np.shape(u), np.shape(v), np.shape(footprint))
        assert (
            len(shapes[0]) == 1 and len(set(shapes)) == 1
        ), f"lookup needs three arrays of n numbers: {shapes}"
        self.count += shapes[0][0]
        return super().lookup(u, v, footprint)

    def write(self, x, y, pixels):
        super().write(x, y, pixels)
        height, width = np.shape(pixels)[:2]
        self.log.append((x, y, width, height))


def _pick(rng, items):
    return items[int(rng.integers(len(items)))]


def _numbers(rng, low, high, count):
    return tuple(float(v) for v in rng.uniform(low, high, count))


def _inverse(matrix):
    """Inverse of an affine matrix, with an exact last row."""
    out = np.eye(4)
    out[:3, :3] = np.linalg.inv(matrix[:3, :3])
    out[:3, 3] = -out[:3, :3] @ matrix[:3, 3]
    return out


def _turn(rng, x, y=None, z=None):
    """A rotation by up to the given angles about the three axes."""
    matrix = np.eye(4)
    for axis, limit in zip("xyz", (x, x if y is None else y, x if z is None else z), strict=True):
        matrix = matrix @ facet.rotation(axis, float(rng.uniform(-limit, limit)))
    return matrix


# ---------------------------------------------------------------- ingredients


def _texture(rng):
    wrap = _pick(rng, ("repeat", "clamp"))
    if rng.random() < 0.1:
        return Counted(facet.checker(_pick(rng, (16, 64)), _pick(rng, (2, 8))).level(0), wrap)
    sides = (1, 2, 4, 8, 16, 32, 64)
    rows, cols = _pick(rng, sides), _pick(rng, sides)
    return Counted(rng.random((rows, cols, 4)), wrap)


def _material(rng, textures, mode=None):
    mode = mode or str(rng.choice(MODES, p=(0.45, 0.33, 0.22)))
    alpha = rng.uniform(0.7, 1.0) if mode == "cutout" else rng.uniform(0.2, 0.95)
    return facet.Material(
        color=(*_numbers(rng, 0.2, 1.0, 3), float(alpha)),
        texture=_pick(rng, textures) if rng.random() < 0.8 else None,
        mode=mode,
        cutoff=float(rng.uniform(0.1, 0.6)),
        double_sided=bool(rng.random() < 0.7),
    )


def _colors(rng, count):
    colors = rng.uniform(0.2, 1.0, (count, 4))
    colors[:, 3] = rng.uniform(0.05, 1.0, count)
    return colors


def _grid(rng):
    """A bumpy sheet of triangles with shared edges (2.4)."""
    n = int(rng.integers(1, 4))
    axis = np.linspace(-1, 1, n + 1)
    x, y = np.meshgrid(axis, axis)
    z = rng.uniform(-0.25, 0.25, x.shape) if rng.random() < 0.6 else np.zeros_like(x)
    positions = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    triangles = []
    for row in range(n):
        for col in range(n):
            a = row * (n + 1) + col
            b, c, d = a + 1, a + n + 2, a + n + 1
            triangles += [(a, b, c), (a, c, d)]
    uvs = positions[:, :2] * rng.uniform(0.3, 2.0) + rng.uniform(-1, 1, 2)
    return facet.Mesh(positions, triangles, uvs=uvs, colors=_colors(rng, len(positions)))


def _soup(rng):
    """Loose triangles, large and small."""
    count = int(rng.integers(1, 5))
    centres = rng.uniform(-0.8, 0.8, (count, 1, 3))
    sizes = 10 ** rng.uniform(-1.0, 0.2, (count, 1, 1))
    positions = (centres + sizes * rng.uniform(-1, 1, (count, 3, 3))).reshape(-1, 3)
    triangles = np.arange(3 * count).reshape(count, 3)
    uvs = rng.uniform(-2, 3, (3 * count, 2))
    return facet.Mesh(positions, triangles, uvs=uvs, colors=_colors(rng, 3 * count))


def patch(rng):
    """A rectangle of the plane z = 0, somewhere in -1 ... 1, cut into triangles in one of several ways."""
    left, bottom = (int(v) / 8 for v in rng.integers(-8, 3, 2))
    width, height = (int(v) / 8 for v in rng.integers(3, 11, 2))
    how = int(rng.integers(3))
    if how == 0:  # a grid
        across, down = (int(v) for v in rng.integers(1, 4, 2))
        x, y = np.meshgrid(
            left + width * np.linspace(0, 1, across + 1), bottom + height * np.linspace(0, 1, down + 1)
        )
        positions = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
        triangles = []
        for row in range(down):
            for col in range(across):
                a = row * (across + 1) + col
                b, c, d = a + 1, a + across + 2, a + across + 1
                triangles += [(a, b, c), (a, c, d)] if rng.random() < 0.5 else [(a, b, d), (b, c, d)]
    else:  # the other diagonal, or a fan around a point inside
        corners = [
            (left, bottom),
            (left + width, bottom),
            (left + width, bottom + height),
            (left, bottom + height),
        ]
        if how == 1:
            triangles = [(0, 1, 3), (1, 2, 3)]
        else:
            corners.append(
                (left + width * int(rng.integers(1, 8)) / 8, bottom + height * int(rng.integers(1, 8)) / 8)
            )
            triangles = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
        positions = [(x, y, 0.0) for x, y in corners]
    positions = np.array(positions, dtype=float)
    uvs = positions[:, :2] * rng.uniform(0.3, 2.0) + rng.uniform(-1, 1, 2)
    return facet.Mesh(positions, triangles, uvs=uvs, colors=_colors(rng, len(positions)))


def _meshes(rng):
    quads = [facet.quad(2, 2, _pick(rng, (1, 2, 3.5))), facet.quad(2, 1.2)]
    return [*quads, _grid(rng), _soup(rng), _soup(rng), facet.box(1.4, 1.1, 0.9)]


def _view(rng):
    if rng.random() < 0.15:
        view = facet.identity()
    else:
        eye = (float(rng.uniform(-3, 3)), float(rng.uniform(-1, 3)), float(rng.uniform(3, 7)))
        view = facet.look_at(eye, _numbers(rng, -1, 1, 3))
    if rng.random() < 0.08:
        view = facet.scaling(-1, 1, 1) @ view
    return view


def _far(rng):
    return float(_pick(rng, (1e7, 1e7, 1e5, 1000.0, float(rng.uniform(4, 12)))))


# ---------------------------------------------------------------- the world


@dataclass
class World:
    scene: facet.Scene
    camera: facet.Camera
    width: int
    height: int
    tile: int
    textures: list
    meshes: list
    materials: list

    # ------------------------------------------------------------ placing

    def _distance(self, rng):
        low = max(2 * self.camera.near, 0.8)
        high = max(low * 1.5, min(12.0, 0.9 * self.camera.far))
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    def _in_eye(self, rng, distance=None, size=None, tilt=75.0, spread=0.8):
        """A matrix from mesh space to eye space."""
        d = distance or self._distance(rng)
        half_height = d / self.camera.focal
        half_width = half_height * self.width / self.height
        x, y = rng.uniform(-spread, spread, 2)
        size = size or float(rng.uniform(0.25, 0.9))
        scale = np.full(3, size * half_height)
        if rng.random() < 0.2:
            scale[int(rng.integers(3))] *= -1  # mirrored
        matrix = facet.translation(float(x * half_width), float(y * half_height), -d)
        matrix = matrix @ _turn(rng, tilt, tilt, 180 if tilt else 0)
        matrix = matrix @ facet.scaling(*(float(v) for v in scale))
        if rng.random() < 0.1:
            shear = np.eye(4)
            shear[0, 1] = rng.uniform(-0.7, 0.7)
            matrix = matrix @ shear
        return matrix

    def _to_world(self, eye_matrix):
        return _inverse(np.array(self.camera.view)) @ eye_matrix

    def _add(self, mesh, material, transform, **options):
        return self.scene.add(mesh, material, transform, **options)

    def _plain(self, rng, mode=None, **options):
        material = (
            _pick(rng, self.materials)
            if mode is None and rng.random() < 0.3
            else _material(rng, self.textures, mode)
        )
        return self._add(_pick(rng, self.meshes), material, self._to_world(self._in_eye(rng)), **options)

    # ------------------------------------------------------------ special arrangements

    def _ground(self, rng):
        """A floor under the eye that reaches behind it and far away (2.1)."""
        size = float(_pick(rng, (8, 40, 100)))
        drop = float(rng.uniform(0.3, 2.0))
        matrix = facet.translation(0.0, -drop, -float(rng.uniform(0, 4)))
        matrix = matrix @ _turn(rng, 0, 45, 20)
        material = _material(rng, self.textures, str(rng.choice(MODES, p=(0.75, 0.2, 0.05))))
        self._add(facet.floor(size, size / _pick(rng, (1, 4))), material, self._to_world(matrix))

    def _wedge(self, rng):
        """A triangle with a corner behind the eye and others far outside the image."""
        d = self._distance(rng)
        half = d / self.camera.focal
        stretch = float(10 ** rng.uniform(0, 3)) if rng.random() < 0.4 else 1.0
        corners = np.array(
            [
                (rng.uniform(-30, -3) * half, rng.uniform(-8, 1) * half, -d * rng.uniform(0.5, 2)),
                (rng.uniform(3, 30) * half, rng.uniform(-8, 1) * half, -d * rng.uniform(0.5, 2)),
                (rng.uniform(-2, 2) * half, rng.uniform(0, 3) * half, rng.uniform(0.2, 3) * d),
            ]
        )
        corners[:, :2] *= stretch  # far outside the image (2.2)
        mesh = facet.Mesh(corners, [(0, 1, 2)], uvs=rng.uniform(-3, 3, (3, 2)), colors=_colors(rng, 3))
        self._add(mesh, _material(rng, self.textures), self._to_world(np.eye(4)))

    def _leaning(self, rng):
        """A large sheet seen at a flat angle, through the near plane."""
        d = float(max(3 * self.camera.near, rng.uniform(0.3, 3)))
        axis = _pick(rng, ("x", "y"))
        angle = float(_pick(rng, (-1, 1)) * rng.uniform(65, 87))
        matrix = facet.translation(*_numbers(rng, -0.4 * d, 0.4 * d, 2), -d)
        matrix = matrix @ facet.rotation(axis, angle)
        matrix = matrix @ facet.scaling(*_numbers(rng, 1.2 * d, 5 * d, 3))
        self._add(_pick(rng, self.meshes[:3]), _material(rng, self.textures), self._to_world(matrix))

    def _at_near(self, rng):
        """A small sheet that the near plane cuts in view (2.1, 3.2)."""
        d = self.camera.near * float(rng.uniform(1.0, 1.6))
        size = d * float(rng.uniform(0.6, 1.4)) / max(self.camera.focal, 1.0)
        axis = _pick(rng, ("x", "y"))
        matrix = facet.translation(*_numbers(rng, -0.4 * size, 0.4 * size, 2), -d)
        matrix = matrix @ facet.rotation(axis, float(_pick(rng, (-1, 1)) * rng.uniform(50, 80)))
        matrix = matrix @ facet.scaling(size, size, size)
        self._add(_pick(rng, self.meshes[:3]), _material(rng, self.textures), self._to_world(matrix))

    def _aligned(self, rng):
        """A flat sheet with corners on sample centres or on tile borders (2.3, 7.1)."""
        d = self._distance(rng)
        s = self.camera.focal * self.height / 2
        step = int(rng.integers(3, 13))
        cols, rows = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        if rng.random() < 0.7:
            offset = 0.5
            left = int(rng.integers(-4, self.width - step))
            top = int(rng.integers(-4, self.height - step))
        else:
            offset, step = 0.0, self.tile
            left = step * int(rng.integers(0, self.width // step))
            top = step * int(rng.integers(0, self.height // step))
        x = left + offset + step * np.arange(cols + 1)
        y = top + offset + step * np.arange(rows + 1)
        x, y = np.meshgrid((x - self.width / 2) * d / s, (self.height / 2 - y) * d / s)
        positions = np.stack([x, y, np.full_like(x, -d)], axis=-1).reshape(-1, 3)
        triangles = []
        for row in range(rows):
            for col in range(cols):
                a = row * (cols + 1) + col
                b, c, e = a + 1, a + cols + 2, a + cols + 1
                pair = [(a, b, c), (a, c, e)] if rng.random() < 0.5 else [(a, b, e), (b, c, e)]
                triangles += [t[::-1] for t in pair] if rng.random() < 0.8 else pair
        count = len(positions)
        mesh = facet.Mesh(
            positions, triangles, uvs=rng.uniform(-1, 2, (count, 2)), colors=_colors(rng, count)
        )
        self._add(mesh, _material(rng, self.textures), self._to_world(np.eye(4)))

    def _crossing_glass(self, rng):
        d = self._distance(rng)
        centre = self._in_eye(rng, d, size=1.0, tilt=0.0, spread=0.4)
        size = float(rng.uniform(0.4, 0.9)) * d / self.camera.focal
        centre = facet.translation(*(float(v) for v in centre[:3, 3]))
        for sign in (-1, 1):
            matrix = centre @ facet.rotation("y", sign * float(rng.uniform(15, 60)))
            matrix = matrix @ facet.scaling(size, size, size)
            material = _material(rng, self.textures, "blend")
            self._add(_pick(rng, self.meshes[:3]), material, self._to_world(matrix))

    def _flush(self, rng):
        """Patches of one wall: in exactly one plane, cut into different triangles (5.7)."""
        matrix = self._to_world(self._in_eye(rng, size=float(rng.uniform(0.6, 1.0)), tilt=55.0, spread=0.4))
        for _ in range(int(rng.integers(2, 4))):
            # Doubling a column of the matrix is exact and keeps the plane.
            scale = facet.scaling(*(float(_pick(rng, (1.0, 1.0, 2.0, 0.5, -1.0))) for _ in range(2)), 1.0)
            self._add(patch(rng), _material(rng, self.textures), matrix @ scale)

    def _tiles(self, rng):
        """Floor tiles that overlap: turned and shifted at will, all at exactly one height (5.7)."""
        height = -float(rng.uniform(0.4, 1.5))
        ahead = float(rng.uniform(2.0, 6.0))
        for _ in range(int(rng.integers(2, 4))):
            matrix = facet.translation(float(rng.uniform(-1, 1)), height, float(rng.uniform(-1, 1)))
            matrix = matrix @ facet.rotation("y", float(rng.uniform(0, 360)))
            size = float(rng.uniform(1.0, 3.0))
            # Where the floor lies is chosen in the world, so that its height stays exact.
            eye = np.array(self.camera.view)
            centre = _inverse(eye) @ np.array([0.0, 0.0, -ahead, 1.0])
            matrix[0, 3] += float(centre[0])
            matrix[1, 3] = float(centre[1]) + height
            matrix[2, 3] += float(centre[2])
            height_now = float(centre[1]) + height
            assert matrix[1].tolist() == [0.0, 1.0, 0.0, height_now]
            self._add(facet.floor(size, 1.0), _material(rng, self.textures), matrix)

    def _thin_layers(self, rng):
        """Two surfaces a tiny step apart, close by or very far away."""
        d = None
        if self.camera.far >= 1e5 and rng.random() < 0.4:
            d = float(10 ** rng.uniform(2, 4.7))
        matrix = self._in_eye(rng, d, size=float(rng.uniform(0.5, 1.0)), tilt=40.0, spread=0.5)
        mesh = _pick(rng, self.meshes[:2])
        step = _pick(rng, THIN)
        pair = [matrix, facet.scaling(step, step, step) @ matrix]
        if rng.random() < 0.5:
            pair.reverse()
        second = "blend" if rng.random() < 0.3 else "opaque"
        for m, mode in zip(pair, ("opaque", second), strict=True):
            self._add(mesh, _material(rng, self.textures, mode), self._to_world(m))

    def _decal(self, rng, base=None):
        candidates = [o for o in self.scene.objects if o.on is None and o.material.mode != "blend"]
        if base is None:
            if not candidates:
                return None
            base = _pick(rng, candidates)
        material = _material(rng, self.textures, str(rng.choice(MODES)))
        if rng.random() < 0.5:
            return self._add(base.mesh, material, np.array(base.transform), on=base)
        shift = facet.translation(*_numbers(rng, -0.6, 0.6, 2), float(rng.uniform(-0.3, 0.3)))
        scale = facet.scaling(*_numbers(rng, 0.3, 1.1, 2), 1.0)
        transform = np.array(base.transform) @ shift @ scale
        return self._add(_pick(rng, self.meshes[:3]), material, transform, on=base)

    def _twin(self, rng):
        """Another object in exactly the same place (5.7)."""
        if not self.scene.objects:
            return None
        other = _pick(rng, self.scene.objects)
        material = other.material
        if rng.random() < 0.7:
            material = _material(rng, self.textures)
        base = other.on
        if not any(base is o for o in self.scene.objects):  # ``on`` cannot name a removed object
            base = None
        twin = self._add(other.mesh, material, np.array(other.transform), on=base)
        if rng.random() < 0.3:
            self.scene.to_back(twin)
        return twin

    # ------------------------------------------------------------ edits

    def edit(self, rng):
        """One random change; returns a description of it."""
        kinds = {
            "move": 16, "material": 20, "visible": 9, "on": 8, "order": 10, "add": 9, "remove": 6,
            "write": 22, "camera": 5, "background": 2, "revert": 8, "nothing": 3,
        }  # fmt: skip
        weights = np.array(list(kinds.values()), dtype=float)
        kind = str(rng.choice(list(kinds), p=weights / weights.sum()))
        if not self.scene.objects and kind in ("move", "material", "visible", "on", "order", "remove"):
            kind = "add"
        if kind == "remove" and len(self.scene.objects) <= 3:
            kind = "add"
        if kind == "add" and len(self.scene.objects) >= 12:
            kind = "remove"
        return getattr(self, "_edit_" + kind)(rng)

    def _choose(self, rng):
        """An object, preferring those that carry decals."""
        bases = [o.on for o in self.scene.objects if o.on is not None]
        bases = [o for o in bases if any(o is other for other in self.scene.objects)]
        if bases and rng.random() < 0.25:
            return _pick(rng, bases)
        return _pick(rng, self.scene.objects)

    def _name(self, obj):
        return next(f"#{k}" for k, other in enumerate(self.scene.objects) if other is obj)

    def _moved(self, rng, obj):
        how = rng.random()
        current = np.array(obj.transform)
        if how < 0.35:
            return self._to_world(self._in_eye(rng)), "placed anew"
        to_eye = np.array(self.camera.view) @ current
        centre = np.append(np.asarray(obj.mesh.positions).mean(axis=0), 1.0)
        depth = max(abs(float((to_eye @ centre)[2])), self.camera.near)
        if how < 0.55:
            step = _numbers(rng, -0.01 * depth, 0.01 * depth, 3)
            return facet.translation(*step) @ current, "nudged"
        if how < 0.8:
            step = _numbers(rng, -0.3 * depth, 0.3 * depth, 3)
            return facet.translation(*step) @ current, "translated"
        if how < 0.9:
            return current @ _turn(rng, 40), "turned"
        step = _numbers(rng, -0.02 * depth, 0.02 * depth, 3)
        return facet.translation(*step) @ current @ facet.scaling(-1.0, 1.0, 1.0), "mirrored"

    def _edit_move(self, rng):
        obj = self._choose(rng)
        obj.transform, how = self._moved(rng, obj)
        return f"move {self._name(obj)}: {how}"

    def _changed_material(self, rng, material):
        what = _pick(rng, ("color", "mode", "cutoff", "double_sided", "texture", "pool", "new", "equal"))
        if what == "color":
            color = (*_numbers(rng, 0.2, 1.0, 3), float(rng.uniform(0.2, 1.0)))
            return replace(material, color=color), what
        if what == "mode":
            mode = _pick(rng, [m for m in MODES if m != material.mode])
            return replace(material, mode=mode), f"mode {mode}"
        if what == "cutoff":
            return replace(material, cutoff=float(rng.uniform(0.1, 0.8))), what
        if what == "double_sided":
            return replace(material, double_sided=not material.double_sided), what
        if what == "texture":
            texture = _pick(rng, [None, *self.textures])
            return replace(material, texture=texture), what
        if what == "pool":
            return _pick(rng, self.materials), "shared material"
        if what == "new":
            return _material(rng, self.textures), "new material"
        return replace(material), "equal copy of the material"

    def _edit_material(self, rng):
        obj = self._choose(rng)
        obj.material, what = self._changed_material(rng, obj.material)
        return f"material {self._name(obj)}: {what}"

    def _edit_visible(self, rng):
        hidden = [o for o in self.scene.objects if not o.visible]
        obj = _pick(rng, hidden) if hidden and rng.random() < 0.6 else self._choose(rng)
        obj.visible = not obj.visible
        return f"visible {self._name(obj)} = {obj.visible}"

    def _edit_on(self, rng):
        objects = self.scene.objects
        decals = [o for o in objects if o.on is not None]
        if decals and rng.random() < 0.45:
            obj = _pick(rng, decals)
            obj.on = None
            return f"on {self._name(obj)} = None"
        bases = [o.on for o in decals]
        free = [o for o in objects if not any(o is b for b in bases)]
        if free:
            obj = _pick(rng, free)
            targets = [o for o in objects if o is not obj and o.on is None]
            if targets:
                obj.on = _pick(rng, targets)
                return f"on {self._name(obj)} = {self._name(obj.on)}"
        return "nothing (no possible decal)"

    def _edit_order(self, rng):
        obj = self._choose(rng)
        name = self._name(obj)
        if rng.random() < 0.5:
            self.scene.to_front(obj)
            return f"to_front {name}"
        self.scene.to_back(obj)
        return f"to_back {name}"

    def _edit_add(self, rng):
        how = rng.random()
        if how < 0.3 and self._twin(rng) is not None:
            return "add a twin"
        if how < 0.55 and self._decal(rng) is not None:
            return "add a decal"
        if how < 0.62:
            self._leaning(rng)
            return "add a leaning sheet"
        if how < 0.66:
            self._thin_layers(rng)
            return "add thin layers"
        if how < 0.73:
            self._aligned(rng)
            return "add an aligned sheet"
        if how < 0.82 and len(self.scene.objects) < 10:
            self._flush(rng)
            return "add patches of one wall"
        visible = bool(rng.random() < 0.9)
        obj = self._plain(rng, visible=visible)
        if rng.random() < 0.2:
            self.scene.to_back(obj)
        return f"add {self._name(obj)}, visible {visible}"

    def _edit_remove(self, rng):
        obj = self._choose(rng)
        name = self._name(obj)
        self.scene.remove(obj)
        return f"remove {name}"

    def _edit_write(self, rng):
        used = [o.material.texture for o in self.scene.objects if o.material.texture is not None]
        texture = _pick(rng, used) if used and rng.random() < 0.85 else _pick(rng, self.textures)
        notes = []
        for _ in range(int(_pick(rng, (1, 1, 1, 2, 3)))):
            x, y = int(rng.integers(texture.width)), int(rng.integers(texture.height))
            most = _pick(rng, (1, 4, 4, 256))  # mostly a small part of the texture (7.7)
            w = int(rng.integers(1, min(most, texture.width - x) + 1))
            h = int(rng.integers(1, min(most, texture.height - y) + 1))
            same = rng.random() < 0.2  # the same values again still count as a change (7.2)
            pixels = np.array(texture.level(0))[y : y + h, x : x + w] if same else rng.random((h, w, 4))
            texture.write(x, y, pixels)
            notes.append(f"{x},{y} size {w}x{h}")
        which = next(k for k, t in enumerate(self.textures) if t is texture)
        return f"write texture {which} at {'; '.join(notes)}"

    def _edit_camera(self, rng):
        view, focal = np.array(self.camera.view), self.camera.focal
        near, far = self.camera.near, self.camera.far
        what = _pick(rng, ("move", "move", "focal", "near", "far", "equal"))
        if what == "move":
            view = facet.translation(*_numbers(rng, -0.3, 0.3, 3)) @ view
        elif what == "focal":
            focal = float(rng.uniform(0.8, 2.5))
        elif what == "near":
            near = float(10 ** rng.uniform(-3, 0))
        elif what == "far":
            far = _far(rng)
        self.camera = facet.Camera(view, focal=focal, near=near, far=far)
        return f"camera: {what}"

    def _edit_background(self, rng):
        self.scene.background = _numbers(rng, 0, 1, 3)
        return "background"

    def _edit_revert(self, rng):
        what = _pick(rng, ("transform", "material", "visible", "order", "on", "camera", "background"))
        if not self.scene.objects:
            what = "background"
        if what == "background":
            old = tuple(float(v) for v in self.scene.background)
            self.scene.background = _numbers(rng, 0, 1, 3)
            self.scene.background = old
        elif what == "camera":
            old = self.camera
            self._edit_camera(rng)
            self.camera = facet.Camera(old.view, focal=old.focal, near=old.near, far=old.far)
        elif what == "order":
            old = self.scene.objects
            self.scene.to_front(_pick(rng, old))
            for obj in old:
                self.scene.to_front(obj)
        else:
            obj = self._choose(rng)
            if what == "transform":
                old = np.array(obj.transform)
                obj.transform = self._moved(rng, obj)[0]
                obj.transform = old
            elif what == "material":
                old = obj.material
                obj.material = self._changed_material(rng, old)[0]
                obj.material = old
            elif what == "visible":
                obj.visible = not obj.visible
                obj.visible = not obj.visible
            else:
                old = obj.on
                if old is not None and any(old is other for other in self.scene.objects):
                    obj.on = None
                    obj.on = old
        return f"change and change back: {what}"

    def _edit_nothing(self, rng):
        return "nothing"


def random_scene(rng):
    width, height = int(rng.integers(40, 73)), int(rng.integers(40, 73))
    camera = facet.Camera(
        _view(rng),
        focal=float(rng.uniform(0.8, 2.5)),
        near=float(10 ** rng.uniform(-3, 0)),
        far=_far(rng),
    )
    textures = [_texture(rng) for _ in range(4)]
    world = World(
        scene=facet.Scene(background=_numbers(rng, 0, 1, 3)),
        camera=camera,
        width=width,
        height=height,
        tile=int(rng.integers(8, 25)),
        textures=textures,
        meshes=_meshes(rng),
        materials=[_material(rng, textures) for _ in range(3)],
    )
    target = int(rng.integers(5, 11))
    for chance, build in (
        (0.45, world._flush),
        (0.3, world._tiles),
        (0.3, world._ground),
        (0.25, world._wedge),
        (0.25, world._leaning),
        (0.2, world._at_near),
        (0.35, world._aligned),
        (0.4, world._crossing_glass),
        (0.3, world._thin_layers),
    ):
        if rng.random() < chance and len(world.scene.objects) < target - 1:
            build(rng)
    decals = int(rng.integers(1, 4)) if rng.random() < 0.8 else 0
    twins = int(rng.random() < 0.45)
    while len(world.scene.objects) < max(2, target - decals - twins):
        world._plain(rng)
    base = None
    for _ in range(decals):
        # Often several on one base, so that they lie in layers.
        drawn = world._decal(rng, base if base is not None and rng.random() < 0.6 else None)
        base = None if drawn is None else drawn.on
    for _ in range(twins):
        world._twin(rng)
    while len(world.scene.objects) < 4:
        world._plain(rng)
    for _ in range(int(rng.integers(0, 4))):
        obj = _pick(rng, world.scene.objects)
        (world.scene.to_front if rng.random() < 0.5 else world.scene.to_back)(obj)
    return world
