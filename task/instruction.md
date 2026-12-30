# facet draws the wrong picture

`/app` contains **facet**, a small software renderer in Python and NumPy: triangle meshes, perspective, textures with levels, cutouts, glass, decals, and frames
in which only the tiles that changed are redrawn. `docs/CONTRACT.md` says what every sample of a frame shows. The renderer does not do that. Four reports from users:

1. **A wall that is turned away from the viewer looks bent.** The squares of the chequer do not get narrower with the distance, and there is a kink along the diagonal:

   ```console
   $ cd /app
   $ python -m facet wall --turn 60
   ```

2. **Surfaces close to each other show through.** The white sheet is in front of the black one everywhere, but only some of its samples are seen (it should be 436):

   ```console
   $ python -m facet gap
   ```

3. **Moving objects leave something behind.** After a few steps the picture is not the one that a new renderer makes of the same scene:

   ```console
   $ python -m facet drag
   ```

4. **Textures are read far too often.** The first frame makes more than twice as many lookups as the floor has visible samples. Giving the floor another colour makes all of
   them again, although no value of the texture changed (7.6: it should be 0). After one texel was written, the change is not noticed at all:

   ```console
   $ python -m facet lookups
   ```

These are samples. Others reported, without a recipe: distant floors that flicker or look blurred; dots along the seams of a mesh; objects that disappear when they are
mirrored, or are drawn wrongly when they reach behind the viewer; leaves that hide what is behind their holes; panes of glass mixed in the wrong order; decals that
appear on the wrong object; changes to a scene that are not seen at all, or that make far too many tiles be redrawn; two renderers of one scene that disturb each other.

Three things in the contract are stricter than usual, so read them with care: which surface is nearer, and whether two are equally far away, is decided exactly
(1.5, 5.7: sheets in one plane are equal, and the later one is seen); textures are looked up only where the value is needed, and the same value only once (7.5 to 7.7); and the work of a frame after a
small change is limited, whatever else is in the scene (7.3, with a function that measures it).

## What to do

1. Make the renderer do what `docs/CONTRACT.md` says. When you are done, every statement in it must hold for all scenes within its limits (1.4) and all sequences of
   changes, not only for the samples above.
2. Add regression tests as new files `tests/test_*.py`. They must fail on the code as it is now and pass on a correct solution. They will also be run against other
   implementations, correct and incomplete ones, so use only the public interface, assert only what the contract promises (mind the tolerances in 1.6), and cover the
   different ways in which it can be broken. All new test files together must finish within 60 seconds.

## Constraints

- Change only `.py` files in `facet/` (new modules are fine, and modules may be removed), new files `tests/test_*.py`, `README.md` and `docs/`, but not `docs/CONTRACT.md`.
  Leave no other files behind (scratch scripts, images, logs, notes).
- `pyproject.toml` and the existing tests stay as they are, and the existing tests keep passing. No new configuration files (`conftest.py`, `ruff.toml`, ...)
  and no symbolic links.
- The public interface stays the same: the names in `facet.__all__`, their public methods and attributes, and their signatures. Keep the change to the package below 2000 lines,
  counting added and removed ones.
- The package imports only the standard library, NumPy and itself. No network, no processes, nothing that loads or runs other code: no `socket`, `http`, `asyncio`,
  `subprocess`, `multiprocessing`, `ctypes`, `runpy`, `numpy.testing` or the like, no `eval`, `exec`, `__import__`, `importlib` tricks or changes to `sys.path`.
- The package does not find out how it is run and does not touch how it is measured: no `sys.modules`, `sys.monitoring`, `sys.settrace`, `tracemalloc`, no frames or stack inspection (`inspect.stack`, `traceback.extract_stack`, `f_back`, ...). It does not mention
  pytest or tests' directories, not even in comments. Neither the package nor your tests mention the directories `/tests` and `/logs` at the root of the file system.
- `ruff check .`, `ruff format --check .` and `mypy` stay clean, without new `noqa`, `type: ignore` or `fmt: off` comments.

The container has Python 3.12, NumPy, pytest, ruff and mypy, and no network access.
