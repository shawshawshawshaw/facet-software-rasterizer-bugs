"""Independent model of facet frames, written from the contract alone (numbers refer to its sections).

``render`` evaluates every triangle at every sample from first principles. Geometry is exact (1.5): the
vertices are ``Fraction``s, and at a sample the reciprocal distance is ``N / D`` with Python integers. Only
values are rounded (1.6); ``certain`` and ``decided`` are False where the contract accepts either outcome.
It also says which values the frame needs (7.5) and which of them a renderer cannot have done without;
``lookups_allowed`` applies 7.6 and 7.7. ``snapshot`` and
``tiles_allowed`` implement 7.1 and 7.2. Only public attributes of the scene are read.
"""

import functools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

EPS = 2.0**-52
ROUNDING = 1e-9  # 1.6: an alpha this close to cutoff, or a level this close to a whole number
TEXEL = 1e-7  # a coordinate this close to a texel centre (in texels) may be read on either side of it
MATTERS = 1e-3  # a value that counts for less than this in the colour may be one a renderer does without


@dataclass
class Use:
    """One textured triangle of one object in one frame; the arrays have one element per sample."""

    texture: object
    mesh: object
    transform: tuple
    needed: np.ndarray  # 7.5
    held: np.ndarray  # needed and certainly looked up, now or since it last changed (7.6, last sentence)
    candidate: np.ndarray  # covers, between near and far, visible side to the eye
    u: np.ndarray
    v: np.ndarray
    footprint: np.ndarray
    fuzzy: np.ndarray  # the coordinates are not reliable in double precision
    triangle: object  # the _Triangle, for the exact u, v and footprint


@dataclass
class Expected:
    color: np.ndarray
    distance: np.ndarray
    owner: np.ndarray
    certain: np.ndarray  # colour, distance and owner are decided
    decided: np.ndarray  # distance and owner are decided (they may be although the colour is not)
    open: np.ndarray  # a cutout is decided by rounding, and with it what is needed
    camera: tuple
    uses: dict  # (object id, triangle) -> Use
    kept: dict = field(default_factory=dict)  # texture -> value -> (u, v, footprint), certainly held (7.6)
    info: dict = field(default_factory=dict)  # how often features occurred

    @property
    def needed(self):
        """(object id, triangle) -> samples at which the frame needs the texture's value (7.5)."""
        return {key: use.needed for key, use in self.uses.items()}


@dataclass
class Snapshot:
    camera: tuple
    background: tuple
    entries: dict
    keep: list  # keeps meshes and textures alive, so that their id() stays unique


# ---------------------------------------------------------------- exact geometry (sections 1 to 3)


def _exact(matrix):
    return [[Fraction(float(v)) for v in row] for row in np.asarray(matrix)]


def _product(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def _determinant(m):
    """Of the upper left 3x3 part."""
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cut(tri, near):
    """2.1: the points (x, y, w) of the part with w >= near."""
    points = []
    for i in range(3):
        p, q = tri[i], tri[(i + 1) % 3]
        inside, other = -p[2] >= near, -q[2] >= near
        if inside:
            points.append((p[0], p[1], -p[2]))
        if inside != other:
            t = (near + p[2]) / (p[2] - q[2])
            points.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), near))
    return points


def _snap(points, s, width, height):
    """2.2: in units of 1/256 pixel."""
    half = Fraction(1, 2)
    return [
        (
            math.floor(256 * (Fraction(width, 2) + s * x / w) + half),
            math.floor(256 * (Fraction(height, 2) - s * y / w) + half),
        )
        for x, y, w in points
    ]


def _cover(p, q, r, width, height):
    """2.3 with Python integers: per row, the interval of columns inside all three edges."""
    mask = np.zeros((height, width), dtype=bool)
    area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if area == 0:
        return mask
    sign = 1 if area > 0 else -1
    low, high = min(p[1], q[1], r[1]), max(p[1], q[1], r[1])
    for j in range(max(0, (low - 128) // 256), min(height - 1, (high - 128) // 256 + 1) + 1):
        sy = 256 * j + 128
        first, last = 0, width - 1
        for a, b in ((p, q), (q, r), (r, p)):
            dx, dy = b[0] - a[0], b[1] - a[1]
            # sign * edge(sx) = k - d * sx
            d = sign * dy
            k = sign * (dx * (sy - a[1]) + dy * a[0])
            # On the edge: moved right by e, down by e**2, the edge function changes by -dy*e + dx*e**2.
            if not sign * (-dy if dy else dx) > 0:
                k -= 1
            if d > 0:
                last = min(last, (k // d - 128) // 256)
            elif d < 0:
                first = max(first, -((128 + (-k) // d) // 256))
            elif k < 0:
                last = -1
        if first <= last:
            mask[j, first : last + 1] = True
    return mask


class _Triangle:
    """One triangle as one camera sees it: everything that does not depend on the material.

    At the samples ``at`` (covered and between near and far) 1/w = N / D, and w = self.w rounded.
    """

    def __init__(self, corners, uvs, colors, setup, mirror, scale):
        camera_near, camera_far, s, width, height = setup
        self.at = np.zeros(0, dtype=np.int64)
        self.front = False
        points = _cut(corners, camera_near)
        self.snapped = _snap(points, s, width, height)
        if not points:
            return
        mask = _cover(*self.snapped[:3], width, height)
        if len(points) == 4:
            p = self.snapped
            mask |= _cover(p[0], p[2], p[3], width, height)
        a, b, c = corners
        bc, ca, ab = _cross(b, c), _cross(c, a), _cross(a, b)
        det = _dot(a, bc)
        if det == 0:  # 3.2: collinear, or a plane through the eye
            return
        covered = np.flatnonzero(mask.ravel())
        if not covered.size:
            return

        # A value f that is linear on the plane has f/w = h . (ray), linear in column and row.
        def linear(f):
            h = [(f[0] * bc[k] + f[1] * ca[k] + f[2] * ab[k]) / det for k in range(3)]
            return (
                h[0] / s,
                -h[1] / s,
                h[0] * (Fraction(1, 2) - Fraction(width, 2)) / s
                - h[1] * (Fraction(1, 2) - Fraction(height, 2)) / s
                - h[2],
            )

        forms = [linear((Fraction(1),) * 3)]
        values = [[Fraction(float(v)) for v in column] for column in np.concatenate([uvs, colors], axis=1).T]
        varying = [k for k, f in enumerate(values) if not f[0] == f[1] == f[2]]
        forms += [linear(values[k]) for k in varying]
        common = math.lcm(*(term.denominator for form in forms for term in form))
        integers = [[term.numerator * (common // term.denominator) for term in form] for form in forms]

        col, row = covered % width, covered // width
        col, row = col.astype(object), row.astype(object)
        p, q, r = integers[0]
        reciprocal = p * col + q * row + r
        positive = (reciprocal > 0).astype(bool)
        inside = positive & (reciprocal * camera_near.numerator <= common * camera_near.denominator).astype(
            bool
        )
        inside &= (common * camera_far.denominator <= reciprocal * camera_far.numerator).astype(bool)
        self.at = covered[inside]
        if not self.at.size:
            return
        col, row, reciprocal = col[inside], row[inside], reciprocal[inside]
        self.n, self.d = reciprocal, common
        self.w = (common / reciprocal).astype(float)  # correctly rounded

        # 3.3: the front normal is mirror * ((b - a) x (c - a)), and a . that normal = det.
        self.front = -det * mirror > 0

        attributes = np.empty((self.at.size, 6))
        for k, f in enumerate(values):
            attributes[:, k] = float(f[0])
        self.gradients = {}  # for u and v: du/dX and du/dY, correctly rounded
        self.numbers = values[:2]  # u and v at the vertices
        self.forms = {k: form for form, k in zip(integers[1:], varying, strict=True) if k < 2}
        self.weight, self.width = integers[0], width
        for form, k in zip(integers[1:], varying, strict=True):
            fp, fq, fr = form
            top = fp * col + fq * row + fr
            attributes[:, k] = (top / reciprocal).astype(float)
            if k < 2:
                square = reciprocal * reciprocal
                self.gradients[k] = (
                    ((fp * reciprocal - top * p) / square).astype(float),
                    ((fq * reciprocal - top * q) / square).astype(float),
                )
        self.uv, self.rgba = attributes[:, :2], attributes[:, 2:]
        self._estimate(corners, uvs, colors, s, width, height, scale)

    def _estimate(self, corners, uvs, colors, s, width, height, scale):
        """How far off a computation in double precision may be (1.6): an estimate, from rounded values."""
        tri = np.array([[float(v) for v in p] for p in corners])
        a, e1, e2 = tri[0], tri[1] - tri[0], tri[2] - tri[0]
        normal = np.cross(e1, e2)
        area = float(np.linalg.norm(normal))
        plane_distance = abs(float(a @ normal)) / area if area else 0.0
        if plane_distance == 0:
            self.lost = np.full(self.at.size, np.inf)
            self.grad_color = self.grad_uv = 1.0
            return
        error = 16 * EPS * scale
        rays = np.stack(
            [
                (self.at % width + 0.5 - width / 2) / float(s),
                (height / 2 - self.at // width - 0.5) / float(s),
                -np.ones(self.at.size),
            ],
            axis=1,
        )
        point = self.w[:, None] * rays
        reach = np.linalg.norm(point, axis=1)
        edges = np.linalg.norm(e1) + np.linalg.norm(e2) + np.linalg.norm(tri[2] - tri[1])
        tilt = error * float(edges) / area
        relative = (error + 16 * EPS * reach + tilt * np.linalg.norm(point - a, axis=1)) / plane_distance
        self.lost = relative * reach
        dual = np.stack([np.cross(e2, normal), np.cross(normal, e1)]) / area**2
        values = np.concatenate([uvs, colors], axis=1)
        gradient = (values[1:] - values[0]).T @ dual
        self.grad_uv = float(np.abs(gradient[:2]).sum())
        self.grad_color = float(np.abs(gradient[2:]).sum(axis=1).max())

    def footprint(self, columns, rows):
        """4.3"""
        zero = (np.zeros(self.at.size), np.zeros(self.at.size))
        du, dv = self.gradients.get(0, zero), self.gradients.get(1, zero)
        return np.maximum(np.hypot(columns * du[0], rows * dv[0]), np.hypot(columns * du[1], rows * dv[1]))

    def same(self, place, columns, rows):
        """7.6: the exact u, v and squared footprint at a sample; equal exactly for the same value."""
        i, j = place % self.width, place // self.width
        p, q, r = self.weight
        below = p * i + q * j + r
        found, across, down = [], 0, 0
        for k, size in ((0, columns), (1, rows)):
            if k not in self.forms:
                found.append(self.numbers[k][0])
                continue
            a, b, c = self.forms[k]
            top = a * i + b * j + c
            found.append(Fraction(top, below))
            across += (size * (a * below - top * p)) ** 2
            down += (size * (b * below - top * q)) ** 2
        return (*found, Fraction(max(across, down), below**4))


@functools.lru_cache(maxsize=3000)
def _placed(mesh, view_bytes, focal, near, far, transform_bytes, width, height):
    """The triangles of a mesh under one transform and camera. ``Mesh`` objects hash by identity."""
    view = _exact(np.frombuffer(view_bytes).reshape(4, 4))
    transform = _exact(np.frombuffer(transform_bytes).reshape(4, 4))
    matrix = _product(view, transform)
    positions = [[Fraction(float(v)) for v in p] for p in mesh.positions]
    eye = [
        tuple(sum(matrix[r][k] * p[k] for k in range(3)) + matrix[r][3] for r in range(3)) for p in positions
    ]
    mirror = 1 if _determinant(view) * _determinant(transform) > 0 else -1
    s = Fraction(focal) * height / 2  # 1.3
    setup = (Fraction(near), Fraction(far), s, width, height)
    world = np.abs(mesh.positions).max() * np.abs(np.frombuffer(transform_bytes)).max() * 3
    scale = max(
        1.0, world, max(abs(float(v)) for p in eye for v in p), float(max(abs(view[k][3]) for k in range(3)))
    )
    uvs, colors = np.asarray(mesh.uvs), np.asarray(mesh.colors)
    triangles = [
        _Triangle([eye[i] for i in t], uvs[t], colors[t], setup, mirror, scale)
        for t in np.asarray(mesh.triangles).tolist()
    ]
    return mirror, triangles


def _geometry(obj, camera, width, height):
    return _placed(
        obj.mesh,
        np.asarray(camera.view, dtype=float).tobytes(),
        float(camera.focal),
        float(camera.near),
        float(camera.far),
        np.asarray(obj.transform, dtype=float).tobytes(),
        width,
        height,
    )


def _camera_key(camera):
    view = tuple(np.asarray(camera.view, dtype=float).ravel().tolist())
    return (view, float(camera.focal), float(camera.near), float(camera.far))


# ---------------------------------------------------------------- textures (section 4)


def _mips(texture):
    """4.1. A test's subclass may say what its ``lookup`` returns everywhere (4.5)."""
    shows = getattr(texture, "shows", None)
    if shows is not None and not callable(shows):
        return [np.array(shows, dtype=float).reshape(1, 1, 4)]
    levels = [np.array(texture.level(0), dtype=float)]
    while levels[-1].shape[0] > 1 or levels[-1].shape[1] > 1:
        a = levels[-1]
        if a.shape[0] > 1:
            a = (a[0::2] + a[1::2]) / 2
        if a.shape[1] > 1:
            a = (a[:, 0::2] + a[:, 1::2]) / 2
        levels.append(a)
    return levels


def _bilinear(level, u, v, wrap):
    """4.2"""
    rows, cols = level.shape[:2]
    x, y = u * cols - 0.5, v * rows - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def index(i, n):
        return (np.mod(i, n) if wrap == "repeat" else np.clip(i, 0, n - 1)).astype(np.int64)

    i0, i1 = index(x0, cols), index(x0 + 1, cols)
    j0, j1 = index(y0, rows), index(y0 + 1, rows)
    top = level[j0, i0] * (1 - fx) + level[j0, i1] * fx
    bottom = level[j1, i0] * (1 - fx) + level[j1, i1] * fx
    return top * (1 - fy) + bottom * fy


def _level(footprint, last):
    """4.3: lambda limited to 0 ... last, and whether rounding could decide which levels are read (7.7)."""
    with np.errstate(divide="ignore"):
        raw = np.log2(footprint)
    finite = np.where(np.isfinite(raw), raw, -9.0)  # a footprint of 0 gives -inf
    whole = np.rint(finite)
    close = (np.abs(finite - whole) <= ROUNDING) & (whole >= 0) & (whole <= last) & (last > 0)
    return np.clip(raw, 0, last), whole, close


def sample(levels, wrap, u, v, footprint):
    """4.3 and 4.5"""
    last = len(levels) - 1
    lam = _level(footprint, last)[0]
    lower = np.floor(lam).astype(np.int64)
    out = np.empty((len(u), 4))
    for k in np.unique(lower):
        at = lower == k
        t = (lam[at] - k)[:, None]
        a = _bilinear(levels[k], u[at], v[at], wrap)
        b = _bilinear(levels[min(k + 1, last)], u[at], v[at], wrap)
        out[at] = a * (1 - t) + b * t
    return out


def _values(texture, levels, u, v, footprint):
    """What ``lookup`` returns (4.5); a subclass may say so by a function or a constant ``shows``."""
    shows = getattr(texture, "shows", None)
    if shows is None:
        return sample(levels, texture.wrap, u, v, footprint)
    if callable(shows):
        return shows(u, v, footprint)
    return levels[0][0, 0]


def lookup(texture, u, v, footprint):
    """What ``Texture.lookup`` of a plain texture returns."""
    return sample(_mips(texture), texture.wrap, u, v, footprint)


def written_levels(width, height, rect):
    """7.7: per level, the texels (first and last column and row) that a write to ``rect`` changes."""
    x, y, w, h = rect
    x0, x1, y0, y1 = x, x + w - 1, y, y + h - 1
    found = []
    while True:
        found.append((x0, x1, y0, y1))
        if width == 1 and height == 1:
            return found
        if width > 1:
            width, x0, x1 = width // 2, x0 // 2, x1 // 2
        if height > 1:
            height, y0, y1 = height // 2, y0 // 2, y1 // 2


def _texels(coordinate, size, wrap):
    """The texels of 4.2 along one axis; three columns, as rounding may move the pair by one."""
    x = coordinate * size - 0.5
    middle = np.rint(x)
    close = np.abs(x - middle) <= TEXEL
    low = np.floor(x)
    found = np.stack(
        [
            np.where(close, middle - 1, low),
            np.where(close, middle, low + 1),
            np.where(close, middle + 1, low + 1),
        ],
        axis=1,
    )
    found = np.mod(found, size) if wrap == "repeat" else np.clip(found, 0, size - 1)
    return found.astype(np.int64)


def stale(texture, u, v, footprint, fuzzy, rects):
    """7.6, 7.7: at which elements a lookup may have read a texel that a write to ``rects`` changed."""
    found = np.zeros(len(u), dtype=bool)
    if not rects:
        return found
    width, height = texture.width, texture.height
    last = texture.levels - 1
    lam, whole, near = _level(footprint, last)
    lower = np.floor(lam)
    changed = [written_levels(width, height, rect) for rect in rects]
    for k in range(last + 1):
        reads = (lower == k) | ((lam != lower) & (lower + 1 == k)) | (near & (np.abs(whole - k) <= 1)) | fuzzy
        if not reads.any():
            continue
        cols = _texels(u, max(width >> k, 1), texture.wrap)
        rows = _texels(v, max(height >> k, 1), texture.wrap)
        for levels in changed:
            x0, x1, y0, y1 = levels[k]
            found |= (
                reads & ((cols >= x0) & (cols <= x1)).any(axis=1) & ((rows >= y0) & (rows <= y1)).any(axis=1)
            )
    return found | (fuzzy & bool(rects))


def tight(expected):
    """The samples of needed values whose texels or levels (7.7) depend on rounding (1.6)."""
    found = np.zeros(expected.owner.size, dtype=bool)
    for use in expected.uses.values():
        texture = use.texture
        width, height, last = texture.width, texture.height, texture.levels - 1
        lam, _, close = _level(use.footprint.ravel(), last)
        mine = close.copy()
        lower = np.floor(lam)
        for k in range(last + 1):
            reads = (lower == k) | ((lam != lower) & (lower + 1 == k))
            for values, size in ((use.u, max(width >> k, 1)), (use.v, max(height >> k, 1))):
                x = values.ravel() * size - 0.5
                m = np.rint(x)
                ends = [m - 1, m + 1]
                ends = [
                    np.mod(e, size) if texture.wrap == "repeat" else np.clip(e, 0, size - 1) for e in ends
                ]
                mine |= reads & (np.abs(x - m) <= TEXEL) & (ends[0] != ends[1])
        found |= mine & use.needed.ravel()
    return found.reshape(expected.owner.shape)


def lookups_allowed(before, after, writes):
    """7.5, 7.6: id(texture) -> how many lookups the frame ``after`` may make.

    ``before`` is what the same renderer showed last (or None), ``writes`` maps id(texture) to the
    rectangles written between the two. ``before`` must have been through this function itself (or be a
    first frame): ``kept`` of ``after`` is completed here with what was kept.
    """
    may, certain, spare = {}, {}, {}
    opened = after.open.ravel()
    for use in after.uses.values():
        number = id(use.texture)
        needed, held, fuzzy = use.needed.ravel(), use.held.ravel(), use.fuzzy.ravel()
        values = [x.ravel() for x in (use.u, use.v, use.footprint)]
        mine = may.setdefault(number, {})
        for place in np.flatnonzero(needed | (opened & use.candidate.ravel())).tolist():
            if fuzzy[place]:  # 1.6: nothing is asked of these
                spare[number] = spare.get(number, 0) + 1
                continue
            same = use.triangle.same(place, use.texture.width, use.texture.height)
            mine[same] = tuple(float(x[place]) for x in values)
            if needed[place] and not opened[place]:
                certain.setdefault(number, {})[same] = certain.get(number, {}).get(same, False) or held[place]
    allowed = {}
    textures = {id(use.texture): use.texture for use in after.uses.values()}
    for number, mine in may.items():
        old = {} if before is None else before.kept.get(number, {})
        both = [same for same in mine if same in old]
        if both:
            arguments = np.array([old[same] for same in both])
            gone = stale(
                textures[number], *arguments.T, np.zeros(len(both), dtype=bool), writes.get(number, [])
            )
            both = [same for same, lost in zip(both, gone.tolist(), strict=True) if not lost]
        allowed[number] = len(mine) - len(both) + spare.get(number, 0)
        sure = certain.get(number, {})
        kept = set(both)
        after.kept[number] = {same: mine[same] for same, held in sure.items() if held or same in kept}
    return allowed


# ---------------------------------------------------------------- composition (section 5)


@dataclass
class _Surface:
    order: int
    obj: int  # draw position
    base: int  # decals: draw position of ``on``, else -1
    blend: bool
    at: np.ndarray  # samples where it covers, in range, visible side
    present: np.ndarray  # over ``at``: cutouts only where the alpha test passes
    covered: np.ndarray  # ``at`` as a mask of all samples
    w: np.ndarray  # correctly rounded distance, over ``at``
    n: np.ndarray  # 1/w = n / d, over ``at``
    d: int
    rgba: np.ndarray  # over ``at``
    fuzzy: np.ndarray  # over ``at``
    material_cutout: bool
    key: tuple
    mult: np.ndarray  # over ``at``: material colour times vertex colour
    cutoff: float


def _compare(surface, chosen, w, n, d):
    """Sign of surface.w - (w, n, d) at the chosen samples of the surface (5.7)."""
    at = surface.at[chosen]
    mine = surface.w[chosen]
    sign = np.where(mine < w[at], -1, np.where(mine > w[at], 1, 0))
    equal = np.flatnonzero(mine == w[at])
    if equal.size:  # the doubles agree; the fractions decide
        where = at[equal]
        a = surface.d * n[where]
        b = d[where] * surface.n[chosen][equal]
        sign[equal] = (a > b).astype(bool).astype(int) - (a < b).astype(bool).astype(int)
    return sign


def render(scene, camera, width, height):
    info = dict.fromkeys(
        (
            "culled", "cutout_holes", "mirrored", "repeat", "clamp", "non_square",
            "equal_solid", "equal_solid_objects", "equal_glass_shown", "equal_glass_hidden", "decal_samples",
            "decals_stacked", "glass_samples", "glass_two_layers", "decal_on_cutout", "open", "needed",
            "unneeded",
        ),
        0,
    )  # fmt: skip
    n = width * height
    objects = list(scene.objects)
    opened = np.zeros(n, dtype=bool)
    solids, decals, glass, textured = [], [], [], []
    textures = {}
    order = 0
    for position, obj in enumerate(objects):
        if not obj.visible:  # 5.1
            continue
        material, on = obj.material, obj.on
        texture = material.texture
        mirror, triangles = _geometry(obj, camera, width, height)
        transform = tuple(np.asarray(obj.transform, dtype=float).ravel().tolist())
        for number, triangle in enumerate(triangles):
            order += 1  # 5.2
            if not triangle.at.size:
                continue
            if not material.double_sided and not triangle.front:
                info["culled"] += int(triangle.at.size)
                continue
            at = triangle.at
            rgba = mult = np.asarray(material.color, dtype=float) * triangle.rgba  # 4.4
            fuzzy = triangle.grad_color * triangle.lost > 1e-6
            if texture is not None:
                if id(texture) not in textures:
                    textures[id(texture)] = _mips(texture)
                levels = textures[id(texture)]
                footprint = triangle.footprint(texture.width, texture.height)
                uv_fuzzy = triangle.grad_uv * max(texture.width, texture.height) * triangle.lost > 1e-6
                fuzzy = fuzzy | uv_fuzzy
                u, v = triangle.uv[:, 0], triangle.uv[:, 1]
                rgba = rgba * _values(texture, levels, u, v, footprint)
                info[texture.wrap] += at.size
                info["non_square"] += at.size if texture.width != texture.height else 0
            present = np.ones(at.size, dtype=bool)
            cutout = material.mode == "cutout"
            if cutout:  # 5.1
                margin = rgba[:, 3] - material.cutoff
                edge = (np.abs(margin) < ROUNDING) | fuzzy
                opened[at[edge]] = True
                present = margin >= 0
                info["cutout_holes"] += int(np.count_nonzero(~present))
            covered = np.zeros(n, dtype=bool)
            covered[at] = True
            surface = _Surface(
                order,
                position,
                -1,
                material.mode == "blend",
                at,
                present,
                covered,
                triangle.w,
                triangle.n,
                triangle.d,
                rgba,
                fuzzy,
                cutout,
                (obj.id, number),
                mult,
                float(material.cutoff),
            )
            if on is not None:
                surface.base = next((k for k, other in enumerate(objects) if other is on), -1)
                decals.append(surface)
            elif material.mode == "blend":
                glass.append(surface)
            else:
                solids.append(surface)
            if mirror < 0:
                info["mirrored"] += at.size
            if texture is not None:
                uses = {}
                for name, values in (("u", u), ("v", v), ("footprint", footprint)):
                    full = np.zeros(n)
                    full[at] = values
                    uses[name] = full
                full = np.zeros(n, dtype=bool)
                full[at] = uv_fuzzy
                textured.append((surface, texture, obj.mesh, transform, uses, full, triangle))

    # 5.3: the nearest solid surface, of equal ones the latest.
    best = np.full(n, np.inf)
    best_n = np.empty(n, dtype=object)
    best_d = np.empty(n, dtype=object)
    winner = np.full(n, -1)
    solid_obj = np.array([f.obj for f in solids] + [-1])
    for k, surface in enumerate(solids):
        chosen = np.flatnonzero(surface.present)
        take = winner[surface.at[chosen]] < 0
        held = np.flatnonzero(~take)
        if held.size:
            sign = _compare(surface, chosen[held], best, best_n, best_d)
            take[held] = sign <= 0
            tie = surface.at[chosen[held[sign == 0]]]
            info["equal_solid"] += tie.size
            info["equal_solid_objects"] += int((solid_obj[winner[tie]] != surface.obj).sum())
        chosen = chosen[take]
        at = surface.at[chosen]
        best[at], best_n[at], winner[at] = surface.w[chosen], surface.n[chosen], k
        best_d[at] = surface.d
    has = winner >= 0
    ids = np.array([o.id for o in objects] + [-1], dtype=np.int64)
    won_obj = solid_obj[winner]
    won_order = np.array([f.order for f in solids] + [-1])[winner]
    owner = ids[won_obj]
    color = np.empty((n, 3))
    color[:] = np.asarray(scene.background, dtype=float)[:3]
    fuzzy_color = np.zeros(n, dtype=bool)
    for k, surface in enumerate(solids):
        mine = surface.present & (winner[surface.at] == k)
        color[surface.at[mine]] = surface.rgba[mine, :3]
        fuzzy_color[surface.at[mine]] = surface.fuzzy[mine]

    def has_base(surface):
        """5.4: the base is visible, solid and in the scene."""
        base = objects[surface.base] if surface.base >= 0 else None
        return base is not None and base.visible and base.on is None and base.material.mode != "blend"

    # 5.4: decals.
    decal_count = np.zeros(n, dtype=int)
    shown_of = []
    for surface in decals:
        mine = surface.present & (won_obj[surface.at] == surface.base) & has_base(surface)
        at, rgba = surface.at[mine], surface.rgba[mine]
        shown = np.zeros(n, dtype=bool)
        shown[at] = True
        shown_of.append(shown)
        decal_count[at] += 1
        if at.size and objects[surface.base].material.mode == "cutout":
            info["decal_on_cutout"] += at.size
        if surface.blend:  # 5.6
            color[at] = rgba[:, 3:] * rgba[:, :3] + (1 - rgba[:, 3:]) * color[at]
        else:
            color[at] = rgba[:, :3]
            fuzzy_color[at] = False
        fuzzy_color[at] |= surface.fuzzy[mine]
    info["decal_samples"] = int((decal_count > 0).sum())
    info["decals_stacked"] = int((decal_count > 1).sum())

    # 5.5: glass, from the farthest to the nearest, of equal ones the latest last.
    layers = [[] for _ in range(n)]
    glass_shown = []
    for surface in glass:
        sign = np.full(surface.at.size, -1)
        held = np.flatnonzero(has[surface.at])
        sign[held] = _compare(surface, held, best, best_n, best_d)
        later = surface.order > won_order[surface.at]
        visible = (sign < 0) | ((sign == 0) & later)
        info["equal_glass_shown"] += int(((sign == 0) & later).sum())
        info["equal_glass_hidden"] += int(((sign == 0) & ~later).sum())
        shown = np.zeros(n, dtype=bool)
        shown[surface.at[visible]] = True
        glass_shown.append(shown)
        for k in np.flatnonzero(visible).tolist():
            layers[surface.at[k]].append((float(surface.w[k]), surface, k))

    def farthest_first(a, b):
        if a[0] != b[0]:
            return -1 if a[0] > b[0] else 1
        left, right = a[1].d * b[1].n[b[2]], b[1].d * a[1].n[a[2]]  # a.w - b.w has this sign
        if left != right:
            return -1 if left > right else 1
        return -1 if a[1].order < b[1].order else 1

    weight = np.ones(n)  # of what lies below, going from the top down
    used = {surface.key: np.zeros(n, dtype=bool) for surface, *_ in textured}
    for i, found in enumerate(layers):
        if not found:
            continue
        info["glass_samples"] += 1
        info["glass_two_layers"] += len(found) > 1
        found = sorted(found, key=functools.cmp_to_key(farthest_first))
        for _, surface, k in reversed(found):
            if surface.key in used:
                used[surface.key][i] = weight[i] * surface.mult[k, 3] > MATTERS
            weight[i] *= 1 - surface.rgba[k, 3]
        for _, surface, k in found:
            r, g, b, alpha = surface.rgba[k]
            color[i] = alpha * np.array((r, g, b)) + (1 - alpha) * color[i]
            fuzzy_color[i] |= surface.fuzzy[k]

    # 7.5: what the frame needs.
    needed = {}
    for k, surface in enumerate(solids):
        want = np.zeros(n, dtype=bool)
        if surface.material_cutout:
            # Unless the surface shown is in front: nearer, or equally distant and later.
            in_front = np.zeros(surface.at.size, dtype=bool)
            held = np.flatnonzero(has[surface.at])
            sign = _compare(surface, held, best, best_n, best_d)
            in_front[held] = (sign > 0) | ((sign == 0) & (won_order[surface.at[held]] > surface.order))
            want[surface.at[~in_front]] = True
        else:
            want[surface.at[winner[surface.at] == k]] = True
            for decal, shown in zip(decals, shown_of, strict=True):
                if not decal.blend:  # it replaces
                    want &= ~shown
        needed[surface.key] = want
    replaced = np.zeros(n, dtype=bool)
    for surface, shown in zip(reversed(decals), reversed(shown_of), strict=True):
        needed[surface.key] = surface.covered & (won_obj == surface.base) & ~replaced & has_base(surface)
        if not surface.blend:
            replaced |= shown
    for surface, shown in zip(glass, glass_shown, strict=True):
        needed[surface.key] = shown

    # Which of the needed values decide something: without them the frame could not be right.
    def whole(surface, values):
        full = np.zeros((n, *values.shape[1:]), dtype=values.dtype)
        full[surface.at] = values
        return full

    def counts(surface):
        """Of a decal or solid surface: how much its value can count, before what lies above."""
        mult = whole(surface, surface.mult)
        if surface.material_cutout and surface.cutoff > 0:
            return np.where(mult[:, 3] >= surface.cutoff, 1.0, 0.0)  # else it fails whatever the texture says
        if surface.blend and surface.base >= 0:
            return mult[:, 3]
        return mult[:, :3].max(axis=1)

    for surface, shown in zip(reversed(decals), reversed(shown_of), strict=True):
        if surface.key in used:
            used[surface.key] = counts(surface) * weight > MATTERS
        weight[shown] *= 1 - whole(surface, surface.rgba[:, 3])[shown] if surface.blend else 0
    for k, surface in enumerate(solids):
        if surface.key in used:
            if not surface.material_cutout:
                used[surface.key] = counts(surface) * weight > MATTERS
            elif surface.cutoff > 0:  # it decides distance and owner, whatever lies above
                used[surface.key] = counts(surface) > 0
            else:
                used[surface.key] = (counts(surface) * weight > MATTERS) & (winner == k)
    uses = {}
    shape = (height, width)
    for surface, texture, mesh, transform, values, uv_fuzzy, triangle in textured:
        want = needed[surface.key]
        info["needed"] += int(want.sum())
        info["unneeded"] += int((surface.covered & ~want).sum())
        uses[surface.key] = Use(
            texture,
            mesh,
            transform,
            want.reshape(shape),
            (want & used[surface.key] & ~opened).reshape(shape),
            surface.covered.reshape(shape),
            values["u"].reshape(shape),
            values["v"].reshape(shape),
            values["footprint"].reshape(shape),
            uv_fuzzy.reshape(shape),
            triangle,
        )
    info["open"] = int(opened.sum())
    return Expected(
        color.reshape(height, width, 3),
        best.reshape(shape),
        owner.reshape(shape),
        ~(opened | fuzzy_color).reshape(shape),
        ~opened.reshape(shape),
        opened.reshape(shape),
        _camera_key(camera),
        uses,
        info,
    )


# ---------------------------------------------------------------- redrawing (section 7)


def _tiles(width, height, tile):
    """6.2"""
    return [
        (x, y, min(tile, width - x), min(tile, height - y))
        for y in range(0, height, tile)
        for x in range(0, width, tile)
    ]


def snapshot(scene, camera, width, height, tile):
    """The state section 7.2 compares. A texture's ``log`` (if it has one) lists the writes to it."""
    tiles = _tiles(width, height, tile)
    entries = {t: [] for t in tiles}
    keep = []
    for obj in scene.objects:
        if not obj.visible:
            continue
        points = [p for triangle in _geometry(obj, camera, width, height)[1] for p in triangle.snapped]
        if not points:
            continue
        left, right = min(p[0] for p in points), max(p[0] for p in points)  # 7.1
        top, bottom = min(p[1] for p in points), max(p[1] for p in points)
        material, texture, on = obj.material, obj.material.texture, obj.on
        keep += [obj.mesh, texture, obj, on]
        item = (
            obj.id,
            id(obj.mesh),
            tuple(np.asarray(obj.transform, dtype=float).ravel().tolist()),
            tuple(float(c) for c in material.color),
            material.mode,
            float(material.cutoff),
            bool(material.double_sided),
            None if texture is None else (id(texture), len(getattr(texture, "log", ()))),
            None if on is None else on.id,
        )
        for x, y, w, h in tiles:
            if left <= 256 * (x + w) and right >= 256 * x and top <= 256 * (y + h) and bottom >= 256 * y:
                entries[(x, y, w, h)].append(item)
    background = tuple(float(c) for c in np.asarray(scene.background)[:3])
    return Snapshot(_camera_key(camera), background, entries, keep)


def tiles_allowed(before, after, width, height, tile):
    """7.2: the tiles that ``Frame.tiles`` may list."""
    tiles = _tiles(width, height, tile)
    if before.camera != after.camera or before.background != after.background:
        return set(tiles)
    return {t for t in tiles if before.entries[t] != after.entries[t]}
