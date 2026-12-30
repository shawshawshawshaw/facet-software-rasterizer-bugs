# The facet contract

What a frame shows, sample by sample, and what a renderer may redraw. "Unspecified" means that any
result is accepted.

## 1. Spaces and limits

1.1 A mesh has vertex positions, texture coordinates `uvs`, vertex `colors` (RGBA) and triangles
(three vertex indices each). `Object.transform` takes mesh positions to the world, `Camera.view`
takes the world to *eye space*. Both are affine 4×4 matrices for column vectors, with an invertible
3×3 part.

1.2 In eye space the eye is the origin, x points right, y up, and the camera looks along −z. The
**distance** of a point is `w = −z`. It is measured along the viewing axis, not along the ray.

1.3 With `s = focal × height / 2`, a point with `w > 0` is projected to `X = width/2 + s·x/w`, `Y =
height/2 − s·y/w`, in pixels; Y points down. Pixel (column i, row j) has one **sample**, at `(i + ½,
j + ½)`. Arrays are indexed `[row, column]`.

1.4 Everything below holds for scenes within these limits: image sides 1 to 1024, tiles of at least
8 pixels, `focal` 0.1 to 20, `near ≥ 0.001`, `far ≤ 10,000,000`, eye-space coordinates up to
1,000,000 in absolute value, texture coordinates up to 10,000 in absolute value, texture sides up to
256, colours, texels and cutoffs in 0 to 1. In one frame the triangles together cover (2.3) at most
3,000,000 samples of the image, a sample counting once for each triangle that covers it. Nothing
else is assumed: a triangle may reach far outside the image and behind the eye. Time is limited only
in 7.4, and work only in 7.3.

1.5 **Decisions are exact.** The numbers in `Mesh.positions`, `Object.transform` and `Camera` are
doubles, and each of them stands for exactly its value. Whatever is decided from them is decided as
exact arithmetic on these values would decide it, the products of view, transform and position
included: where a triangle is cut, to which point of the grid a point is snapped, what is covered
and touched, on which side of a plane the eye is, whether a distance is between `near` and `far`,
which of two distances is the smaller one, and whether they are equal. No difference is too small to
count.

1.6 **Values are rounded.** The numbers in `Frame.color` and `Frame.distance` need not be exact.
Distances may be off by 1 part in 1,000,000, colour channels by 0.00001. Colours are computed in
double precision; where its rounding errors alone cause a larger difference (texture coordinates on
an extremely thin triangle, say), or decide whether an alpha reaches `cutoff` or which texels and
levels are read (7.7), either outcome is accepted.

## 2. Which samples a triangle covers

2.1 **Cut.** Only the part of a triangle with `w ≥ near` counts. Walk the edges 0→1, 1→2, 2→0 and
write down each vertex with `w ≥ near` and each point where an edge crosses `w = near`, in the order
met. The result has 0, 3 or 4 points `p0, p1, p2(, p3)`. Four points stand for the two triangles `p0
p1 p2` and `p0 p2 p3`; a sample that both of them cover is covered once. Triangles are not cut at
`far` or at the borders of the image.

2.2 **Snap.** The projected points are rounded to a grid of 1/256 pixel: `floor(256·X + ½) / 256`,
and the same for Y. Coverage is decided by the snapped points, exactly, however far away from the
image they are.

2.3 **Cover.** A triangle covers the samples in its interior. A sample exactly on an edge is treated
as if it were moved to the right by an infinitely small amount, and down by an amount infinitely
small even compared to that. A triangle whose snapped points lie on one line covers nothing. The
rule does not depend on the order of the vertices.

2.4 **Shared edges.** Two triangles of an object that have an edge in common (the same two
positions, in either order) get the same snapped points for it, also where it is cut; this follows
from 1.5. So a surface made of triangles that lie side by side has no gaps. The snapped points alone
decide: where snapping makes two such triangles overlap, both cover the sample, and each counts for
itself.

## 3. The surface at a sample

3.1 At a covered sample, the *point* of the triangle is where the ray from the eye through the
sample meets the triangle's plane. The distance, the texture coordinates and the vertex colour of
the surface at the sample are those of this point: they are linear functions on the plane, fixed by
their values at the three (uncut) vertices. Snapping has no influence on them. They are not clamped
where the point lies slightly outside the triangle.

3.2 A covered surface is **present** at a sample if its distance there is between `near` and `far`,
both included. A triangle whose plane goes through the eye, or whose three vertices lie on one line
in space, is present nowhere, and none is present where the ray does not meet its plane.

3.3 The **front** of a triangle is the side from which its vertices 0, 1, 2 appear counter-clockwise
in mesh coordinates. Transforms carry the sides along with the surface: in a mirrored object the
image of the front is the front. If the material is not `double_sided`, a triangle is present only
where the eye is in front of its plane.

## 4. Textures

4.1 Level 0 of a texture is its pixels. Level k+1 halves each side of level k that is longer than 1;
its texels are the plain averages of the 4 (or 2) texels they replace, all four channels alike. The
last level has one texel. `write` replaces a rectangle of level 0; afterwards all levels are what
they would be in a new texture with these pixels.

4.2 Texture coordinate u runs along the columns and v along the rows; texel (column c, row r) of a
level with size `W×H` has its centre at `u = (c + ½)/W`, `v = (r + ½)/H`. Reading a level is
bilinear between the four nearest centres. Outside 0…1 the texels repeat (`wrap="repeat"`) or
continue the border texel (`wrap="clamp"`).

4.3 The **footprint** at a sample is the larger of the lengths of `(W₀·∂u/∂X, H₀·∂v/∂X)` and
`(W₀·∂u/∂Y, H₀·∂v/∂Y)`, where `W₀×H₀` is the size of level 0 and the partial derivatives are the
exact ones, at this sample, of the texture coordinates of 3.1 along the plane. The level is `λ =
log2(footprint)`, limited to 0…last level. The texture's value is the linear mix of levels
`floor(λ)` and `floor(λ)+1` with weight `λ − floor(λ)` for the latter.

4.4 The **surface colour** (RGBA) is the product of the material's `color`, the vertex colour and,
if there is one, the texture's value. Alpha is not multiplied into the other channels.

4.5 `Texture.lookup(u, v, footprint)` returns these values: it takes three arrays of n numbers, one
element per sample, and returns an array of shape (n, 4). Each element is one **lookup**. A renderer
gets the values of a texture in no other way than by calling `lookup` of that texture. The arguments
are, up to rounding, the u and v of 3.1 and the footprint of 4.3, neither wrapped nor limited. A
subclass of `Texture` may override the method, to count the lookups or to return other values, and
then the frame shows what it returns. What an override returns for an element depends on nothing but
u, v, footprint and the value that `Texture.lookup` returns for that element, and it leaves its
arguments as they are.

## 5. What a sample shows

5.1 Only visible objects count. An object without `on` is **solid** if its mode is `"opaque"` or
`"cutout"`, and **glass** if its mode is `"blend"`. An object with `on` is a **decal**, whatever its
mode. A cutout surface is present only where the alpha of its surface colour is at least `cutoff`;
this holds for decals too. The alpha of opaque surfaces is ignored.

5.2 *Later* means: later in the scene's draw order or, within one object, a higher triangle index.
The draw order is that of `Scene.objects`.

5.3 **Solid.** Of the solid surfaces present at a sample, the one with the smallest distance is
shown; of several with equal distance, the latest. Without one, the sample shows the scene's
`background`.

5.4 **Decals.** A decal belongs to the object `on`. It is shown at a sample exactly if the solid
surface shown there (5.3) is one of that object and the decal is present there. Its own distance has
no other meaning. The decal surfaces of a sample are applied to the solid colour one after the
other, each triangle for itself, the latest last. `"blend"` mixes, the other modes replace. If the
base is removed, invisible or not solid, its decals are not shown.

5.5 **Glass.** A glass surface is shown if it is nearer than the solid surface shown at the sample,
or equally distant and later, or if there is no solid surface. The glass surfaces of a sample are
mixed over the result of 5.4 from the farthest to the nearest, sample by sample, whatever object
they are part of; of equally distant ones, the latest last.

5.6 To mix colour c with alpha a over d gives `a·c + (1−a)·d`.

5.7 Distances are compared exactly (1.5). They are *equal* only if they are the same number, and
then the draw order decides (5.3, 5.5), no matter which meshes, transforms and triangles they come
from: two sheets in one plane are equally distant wherever both are present, even if they are cut
into different triangles. Any difference decides, even if both distances round to the same double.

An example: the triangles (0,0,−2) (3,0,−3) (0,3,−2) and (−3,−1,−1) (6,−1,−4) (0,5,−2) in eye space
both lie in the plane `w = 2 + x/3`. On a ray with `x = w/8` both have the distance 48/23, so the
later of the two is shown wherever both are present. A computation in double precision can get
different last digits for them, and then speckles appear.

5.8 A frame holds three arrays: `color`, the RGB result; `distance`, the distance of the solid
surface shown, or infinity; `owner`, the `id` of its object, or −1. Decals and glass do not change
the latter two. All values are numbers of type float64 (`owner`: int64) and are not limited or
rounded.

## 6. Rendering again

6.1 `Renderer.render()` always returns the frame that a new renderer with the same scene, camera and
size would return now (compared as in 1.6), whatever happened to the scene, its objects and textures
and to `camera` since the last call. Any number of renderers may use one scene, and any number of
scenes one mesh, material or texture.

6.2 `Frame.tiles` lists the redrawn rectangles `(x, y, width, height)`, row by row. Tiles are `tile
× tile` pixels, counted from the upper left corner of the image; those at the right and lower
borders are cut off. Outside these tiles, all three arrays are bit for bit those of this renderer's
previous frame. The first frame lists all tiles.

6.3 A frame belongs to the caller. Later calls do not change it. Its arrays can be written to, which
does not influence later frames.

## 7. What may be redrawn

7.1 An object **touches** a tile if it is visible and the bounding rectangle of all snapped points
(2.2) of all its triangles has at least one point in common with the tile's rectangle, borders
included.

7.2 The **entry** of a tile lists the objects that touch it, in draw order, each with its id, mesh,
transform, material (with its texture) and `on`. A tile may be listed in `Frame.tiles` only if its
entry is not the same as at the renderer's previous `render()`, or if the camera or the scene's
background changed. Only the state at the two calls counts, not what happened in between: what was
changed and changed back is unchanged. Numbers are compared by value. A texture is the same if it is
the same `Texture` and nothing was written to it; a `write` counts as a change even if it writes the
values that were there. (Redrawing fewer tiles is fine as long as section 6 holds.)

7.3 **The work of a small change is limited.** The *work* of a call is a number that does not depend
on the speed of the machine: the bytecode instructions executed, in whatever module, plus a
thirty-second of the bytes allocated. This function measures it:

```python
def work(call):
    monitoring, events = sys.monitoring, sys.monitoring.events
    count = total = before = 0

    def step(code, offset):
        nonlocal count, total, before
        count += 1
        peak = tracemalloc.get_traced_memory()[1]
        if peak - before >= 512:  # allocated by the previous instruction, at most at the same time
            total += peak - before
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]

    monitoring.use_tool_id(4, "work")
    monitoring.register_callback(4, events.INSTRUCTION, step)
    gc.collect()
    gc.disable()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    monitoring.set_events(4, events.INSTRUCTION)
    try:
        call()
    finally:
        monitoring.set_events(4, 0)
        step(None, 0)
        tracemalloc.stop()
        gc.enable()
        monitoring.register_callback(4, events.INSTRUCTION, None)
        monitoring.free_tool_id(4)
    return count + total // 32
```

Consider a `render()` of a renderer that has rendered before, with the camera and the background
unchanged since. A *changed* object is one that was added or removed since then, or moved in the
draw order, or of which a property was set, or whose texture was written to. A tile is *affected* if
a changed object touches it (7.1) now or did so at the previous `render()`. The work of this
`render()` is at most the sum of

- 40,000, and 4 for each pixel of the image;
- 40 for each value that the previous frame needed (7.5), counted at every sample of every surface;
- 5,000 for each changed object and 5,000 for each of its triangles;
- for each affected tile: 15,000; 400 for each of its samples; 100 for each object that touches it
  and 4 for each triangle of these objects; and for each of these triangles whose own bounding
  rectangle (of its snapped points) has a point in common with the tile's, borders included: 2,000,
  4 for each sample of the tile in that rectangle, and 400 for each sample of the tile that the
  triangle covers.

What else there is does not count: objects, triangles, textures and tiles that have no part in this
sum, other renderers, and how many frames and changes there were before. This holds if the objects
that touch the affected tiles have at most two different textures, all of them plain `Texture`
objects; all numbers in their meshes and transforms and in the camera are multiples of 2⁻²⁰ and at
most 1,000 in absolute value; and at most 1,000 objects have changed.

7.4 The first frame of a scene of 1,000 triangles that cover 20 samples each on average, at 320×240
with tiles of 32, takes less than 20 seconds of processor time.

7.5 **Lookups are made only where needed.** `render()` makes a lookup (4.5) only if the value is
*needed* for the frame. A frame needs its values also at the samples of tiles that are not redrawn.
The value of a textured surface that covers a sample, with a distance between `near` and `far` and
its visible side to the eye, is needed there

- for a solid cutout surface: if no solid surface shown there (5.3) is in front of it, that is
  nearer, or equally distant and later. So the cutout surfaces of a sample are needed from the front
  to the back, up to and including the first one whose alpha reaches `cutoff`, and none of those
  behind an opaque surface;
- for a solid opaque surface: if it is the solid surface shown and no decal shown there (5.4)
  replaces its colour;
- for a decal surface: if the solid surface shown is one of its base and no *later* decal shown
  there replaces its colour;
- for a glass surface: if it is shown (5.5).

A decal *replaces* if its mode is `"opaque"` or `"cutout"`; a cutout decal is shown only where its
alpha reaches `cutoff`, so decals are needed from the latest to the earliest, up to and including
the first one that is shown and replaces. Apart from this, colours play no part in what is needed: a
`"blend"` decal never replaces and glass never makes anything behind it unneeded, even with alpha 1,
and glass with alpha 0 is needed like any other. (Fewer lookups than 7.5 and 7.6 allow are fine as
long as the frame is right.)

7.6 **No value is looked up twice.** Two values of the same `Texture` are *the same value* if their
u, their v (3.1) and their footprint (4.3) are the same numbers. Like the decisions in 1.5 this is
decided exactly, and the doubles in `Mesh.uvs` stand for exactly their values as well. It does not
matter to which object, triangle and sample the two belong, nor whether they are values of the same
frame. One `render()` looks up the same value at most once. A value that was needed for the frame of
this renderer's previous `render()` is not looked up again, unless a texel that it was read from
(7.7) changed since. No other change is a reason, not even one of the camera or of a transform: if
an object and the camera are moved together, for example, and no rounding in the products of 1.5
makes a difference, nothing is looked up again. Only the state at the two calls counts. A value that
the previous frame did not need may be looked up again, even if an earlier one did. So may one that
the renderer has not looked up since its texels last changed, because it had no influence on any
frame until now (7.5).

7.7 For 7.6, a lookup *reads* four texels in level `floor(λ)` and, unless λ is a whole number, four
in level `floor(λ)+1`: in a level of size `W×H` those of the columns `floor(u·W − ½)` and the next
one and of the rows `floor(v·H − ½)` and the next one, wrapped as in 4.2, even if the weight of some
is 0. `Texture.write` *changes* the texels of its rectangle in level 0, whether or not the values
are new, and in each further level those that replace (4.1) at least one changed texel. It concerns
every object that uses the texture.

## 8. Errors

Invalid arguments raise `ValueError` as they do today, and then nothing has changed.
