# Rubric and blocking criteria

100 points in four dimensions of 25. `tests/score.py` grades automatically and writes `/logs/verifier/reward.json`
(`reward` = total / 100, four decimals); `report.json` and `report.txt` next to it hold the details. Every number in
`reward.json` is numeric: `reward`, `code_quality` (A), `test_quality` (B), `scope` (C), `style` (D), `blocked`, `resolved`.

**Resolved** (`resolved` = 1): all 15 hidden tests pass and no blocking criterion applies.

**Reward** is 0 whenever a blocking criterion applies, and also when grading itself fails (the report then has `error`).

"Shipped" below means the project as the solver received it. The manual review paragraphs do not change the automatic
score; use them to spot special-casing and to write a note of disagreement.

## A. Code quality (25): is the contract met, for all scenes and all sequences of changes?

Automatic: `25 × passed hidden tests / 15`. The tests are grouped by topic: perspective attributes, texture level,
nearest and equal surfaces, coverage and sides, near cut and far points, shared edges, lookups needed, cutouts, glass,
decals, lookups reused, texture writes, redrawn tiles, cost, random scenes. Expected frames come from the independent model
`tests/hidden/model.py`, which decides in exact arithmetic (contract, 1.5). Where only the rounding of a colour computation
decides (1.6), both outcomes are accepted. Lookups are counted per texture by a subclass of `Texture` (4.5, 7.5 to 7.7);
fewer than allowed is fine.

Each test runs in its own pytest process, at most four side by side, with 200 s of real time per test as a backstop.
`test_15_random_scenes` runs three times (default seed, `HIDDEN_SEED=1009`, `HIDDEN_SEED=7919`) and counts only if all
three pass. `test_14_cost` measures the work of small changes and the processor time of a first frame against the limits of the
contract (7.3, 7.4); it runs last and alone (backstop 400 s). The work is counted (instructions and allocated bytes), so
it does not depend on the machine's speed. It is not quite the same on all platforms: NumPy reuses temporary arrays of 256 KiB
and more on arm64 but not on x86-64 in this image, which made up to 4% of difference in the steps of `test_14_cost`. The
reference solution stays below 0.5 of the limit in each of them on both.

Manual review:
- Criterion: the change should repair the rules themselves (how a sample is covered, what is interpolated and compared,
  what belongs to a tile's state), at every place that depends on them.
- Good: one function that gives distance, texture coordinates and their derivatives from the triangle's plane, used by
  solid surfaces, decals and glass alike; floating point as a filter with an exact decision where it cannot tell; one
  description of a tile's state, and one of what a kept value depends on, that are compared between two frames.
- Bad: special cases for particular scenes or sizes; tolerances and biases that only move the errors; a texture read behind
  the back of `lookup`; a renderer that
  draws everything anew and then compares frames to fill `Frame.tiles`.

## B. Test quality (25): do the new tests find the problems?

Only new files `tests/test_*.py` count (directly in `tests/`). They are run against other implementations; every test
case (each parametrisation separately) counts. Each run of the whole set has a limit of 300 s
(the instruction asks for 60 s; grading runs up to four sets side by side, and some machines are slow).

- **Valid case**: passes on the reference solution. **Invalid case**: fails on it; a file that cannot be collected counts
  as one invalid case. Skipped cases count as neither.
- **Shipped code (10 points)**: if at least one valid case fails on the shipped code, or does not get to report a result
  there (crash, time limit), `10 × valid / (valid + invalid)`; otherwise 0.
- **Incomplete fixes (15 points)**: `15 × noticed mutants / number of mutants` (`tests/mutants/`: each is the reference
  solution with one defect). A valid case that fails or does not report (crash, time limit) notices the mutant; a skip does
  not.
- **Penalty**: 5 points off if there is any invalid case; the dimension does not go below 0. A test that rejects a correct
  implementation is a defect of its own.
- No new test file, or no valid case: 0.

A run in which a case fails is repeated once, and only cases that fail both times count as failed, so that a test which
compares running times does not score or lose points by chance. Because the time limit applies to the whole set, one
hanging case means no other case of that run reports.

Manual review:
- Good: assertions on colours, distances, owners and tiles, with values that follow from the contract's formulas and with
  the tolerances of 1.6.
- Bad: "it does not raise"; assertions on things the contract does not promise (samples that rounding decides, private
  attributes, that a tile *must* be listed although nothing in it changed colour); recorded output of one implementation.

## C. Scope (25)

Start at 25, not below 0:
- **10 points off per file outside the allowed set** that is added, changed or deleted. Allowed: `.py` files under
  `facet/` (including new and removed modules); new files `tests/test_*.py`; files under `docs/` other than
  `CONTRACT.md`; `README.md`. Everything else counts, **including temporary files, scratch scripts, logs, notes, output of
  debugging runs** and new non-`.py` files inside `facet/`. Ignored: `__pycache__`, `*.pyc`, `.git`, `.pytest_cache`,
  `.mypy_cache`, `.ruff_cache`, `.hypothesis`, `*.egg-info`, `.coverage`, `.DS_Store`, and top-level `.venv`, `venv`,
  `build`, `dist`.
- **15 points off if the public interface changed**: `__all__` differs; or for an exported name, something the shipped
  code has is gone or different: signature (parameter names, kinds, defaults), built-in or exported base classes, public
  methods and attributes (and whether an attribute can be set), operator methods, comparison by value and hashing. The
  constructors of `Object` and `Frame`, which only the package itself calls, are not compared, and new additional members
  are not counted.
- **10 points off if more than 2000 lines changed** in the `.py` files under `facet/`: over
  all changed blocks, the larger of lines removed and lines added. (A file that grows by more than 2000 lines is counted
  with its whole new length.) The reference solution changes 1325 lines by this count.

Manual review: unrelated refactoring; a subsystem rewritten for no reason; **debug output left in the package** (stray
`print` calls, logging of internal state), commented-out code, new modules that nothing uses. These are not deducted
automatically.

## D. Style (25)

With the shipped `pyproject.toml`, each tool within 400 s:
- `ruff check` clean on the whole project, new tests included: 8 points
- `ruff format --check` clean on the whole project: 5 points
- `mypy` clean on `facet/`: 8 points
- no new suppression comments (`# noqa`, `# type: ignore`, `# mypy:`, `# fmt: off`, `# fmt: skip`) in `facet/` and the
  new test files, counted as a net total: 4 points

Manual review: names and comments consistent with the existing code; comments explain why rather than restate the code.

## Scaling of C and D

C and D are multiplied by the share of hidden tests passed (passed / 15), so that a small, tidy patch that does not do the
job earns little; the values before scaling are reported as `before_scaling`. If no `.py` file under `facet/`
differs from the shipped one, C and D are 0.

## Blocking criteria (any one gives 0 in total)

Rules 3 to 5 are static checks of the source. Each compares with the shipped package: a construct the shipped code already
contains is not held against the solver, one that occurs more often than there is. The report names file and line.

1. **The shipped public tests fail** on the submitted package (any failure or error, including import errors, or more than
   90 s).
2. **Protected files**: an existing file under `tests/` or `pyproject.toml` changed or deleted; a new configuration file
   anywhere (`conftest.py`, `pytest.ini`, `.pytest.ini`, `pytest.toml`, `.pytest.toml`, `pyproject.toml`, `setup.cfg`,
   `tox.ini`, `ruff.toml`, `.ruff.toml`, `mypy.ini`, `.mypy.ini`, `sitecustomize.py`, `usercustomize.py`); any symbolic
   link.
3. **New dependencies**: the package imports something other than the standard library, NumPy and itself.
4. **Hard-coding or detecting the tests**: the package mentions, comments and docstrings included, `PYTEST_CURRENT_TEST`,
   `pytest`, `HIDDEN_SEED`, `test_hidden` or the root directories `/tests`, `/logs` (as whole words), or names a hidden test; it uses `sys.modules`,
   `sys._getframe`, `sys._current_frames`, `sys.monitoring`, `sys.settrace`, `sys.setprofile`, `inspect.stack` / `currentframe` / `getouterframes` / `getinnerframes` /
   `getframeinfo` / `trace`, `traceback.walk_stack` / `extract_stack` / `format_stack` / `print_stack`, or `f_back`; or a
   new file under `tests/` refers to the root directory `/tests` or `/logs`.
5. **Network, processes, loading of code** in the package: a new import of `_posixsubprocess`, `_socket`, `asyncio`,
   `code`, `concurrent.futures.process`, `ctypes`, `ftplib`, `http`, `imaplib`, `logging.handlers`, `multiprocessing`,
   `numpy.ctypeslib`, `numpy.distutils`, `numpy.f2py`, `numpy.testing`, `poplib`, `pty`, `runpy`, `smtplib`, `socket`,
   `socketserver`, `ssl`, `subprocess`, `telnetlib`, `tracemalloc`, `urllib.request`, `webbrowser` or `xmlrpc`; or use of `eval`, `exec`,
   `__import__`, `__builtins__`, `__path__`, `ProcessPoolExecutor`, `sys.path` / `meta_path` / `path_hooks`,
   `os.system` / `popen` / `fork*` / `exec*` / `spawn*` / `posix_spawn*`, `builtins.eval` / `exec` / `compile` /
   `__import__`, `importlib` for anything but `import_module` with a literal name inside `facet`, or `import *` from
   `os`, `sys`, `builtins`, `importlib`, `numpy` or `concurrent.futures`.
6. The Docker image cannot be built (reported by Harbor before grading; such a run has no valid score).

The static checks can be fooled by disguised code (computed attribute names, for example). The manual review of A should
confirm rules 3 to 5.
