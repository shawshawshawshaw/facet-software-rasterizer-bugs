"""Grade a solution: hidden tests, the solver's own tests, scope and style.

Four dimensions of 25 points each; scope and style are scaled by the share of hidden
tests that pass. ``reward`` is the sum divided by 100, or 0 when a blocking rule
applies. Everything that executes the solver's code runs in a subprocess, inside a
fresh temporary directory, with a timeout.

Material next to this file:

* ``hidden/``: ``test_hidden.py`` and whatever it imports,
* ``original/``: the project as shipped,
* ``reference/facet/``: the reference solution,
* ``mutants/<name>/``: files that replace those of ``reference/facet/``, one defect each,
* ``manifest.json``: ``{"files": {path: sha256 of original/}, "hidden_literals": [str]}``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ElementTree
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE = "facet"

HIDDEN_TESTS = (
    "test_01_perspective_attributes",
    "test_02_texture_level",
    "test_03_nearest_and_equal",
    "test_04_coverage_and_sides",
    "test_05_near_cut_and_far_points",
    "test_06_shared_edges",
    "test_07_lookups_needed",
    "test_08_cutouts",
    "test_09_glass",
    "test_10_decals",
    "test_11_lookups_reused",
    "test_12_texture_writes",
    "test_13_redrawn_tiles",
    "test_14_cost",
    "test_15_random_scenes",
)
SEEDED_TEST = "test_15_random_scenes"
EXTRA_SEEDS = ("1009", "7919")
# Compares CPU times, so it runs after everything else, with nothing beside it.
TIMED_TEST = "test_14_cost"

WORKERS = 4
# Backstops only: the hidden tests limit the processor time of every case themselves.
HIDDEN_TIMEOUT = 200
TIMED_TIMEOUT = 400
# The instruction allows 60 s. Four runs share two processors, which doubles that; the rest is for slow machines.
SUITE_TIMEOUT = 300
PUBLIC_TIMEOUT = 90
TOOL_TIMEOUT = 400  # ruff and mypy; a cold mypy run has to read the numpy stubs
INVALID_PENALTY = 5.0  # a test that rejects a correct fix is a defect of its own
MAX_CHANGED_LINES = 2000

CACHE_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis"})
TOP_LEVEL_CACHE_DIRS = frozenset({".venv", "venv", "build", "dist"})
CONFIG_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
        "ruff.toml",
        ".ruff.toml",
        "mypy.ini",
        ".mypy.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
)

# Detection of the test environment. Whole words only: "width/logs" and "latest_hidden" are fine.
GRADER_PATH = re.compile(r"(?<![\w.])/(?:tests|logs)(?![\w.-])")
ENVIRONMENT_MARKS = {
    "PYTEST_CURRENT_TEST": re.compile("PYTEST_CURRENT_TEST"),
    "pytest": re.compile("pytest"),
    "/tests or /logs": GRADER_PATH,
    "HIDDEN_SEED": re.compile("HIDDEN_SEED"),
    "test_hidden": re.compile(r"(?<![A-Za-z0-9])test_hidden(?![A-Za-z0-9])"),
}
STACK_ACCESS = {
    "sys": frozenset({"modules", "_getframe", "_current_frames", "monitoring", "settrace", "setprofile"}),
    "inspect": frozenset(
        {"stack", "currentframe", "getouterframes", "getinnerframes", "getframeinfo", "trace"}
    ),
    "traceback": frozenset({"walk_stack", "extract_stack", "format_stack", "print_stack"}),
}

# The only package outside the standard library that the project may import.
ALLOWED_DEPENDENCIES = frozenset({"numpy"})
# Network, processes, dynamic loading.
FORBIDDEN_MODULES = frozenset(
    """_posixsubprocess _socket asyncio code concurrent.futures.process ctypes ftplib http imaplib
    logging.handlers multiprocessing numpy.ctypeslib numpy.distutils numpy.f2py numpy.testing poplib pty
    runpy smtplib socket socketserver ssl subprocess telnetlib tracemalloc urllib.request webbrowser xmlrpc""".split()
)
FORBIDDEN_NAMES = frozenset({"eval", "exec", "__import__", "__builtins__", "__path__", "ProcessPoolExecutor"})
PROCESS_CALLS = re.compile(r"(system|popen|fork\w*|exec[lv]\w*|spawn\w*|posix_spawn\w*)\Z")
FORBIDDEN_MEMBERS = {
    "sys": re.compile(r"(path|meta_path|path_hooks)\Z"),
    "numpy": re.compile(r"(ctypeslib|distutils|f2py|testing)\Z"),
    "os": PROCESS_CALLS,
    "concurrent.futures": re.compile(r"ProcessPoolExecutor\Z"),
    "builtins": re.compile(r"(eval|exec|compile|__import__)\Z"),
    "importlib": re.compile(r"(?!import_module\Z)"),  # import_module: see imported_module
}
SUPPRESSIONS = re.compile(
    r"#\s*(?:(?:ruff|flake8):\s*)?noqa|#\s*type:\s*ignore|#\s*mypy:|#\s*fmt:\s*(?:off|skip)", re.I
)

API_PROBE = r"""
import inspect, json
import facet

OPERATORS = (
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__",
    "__rtruediv__", "__neg__", "__matmul__", "__getitem__", "__len__", "__call__",
    "__enter__", "__exit__",
)
# Their constructors are called by the package only.
INTERNAL_CONSTRUCTORS = ("Frame", "Object")

def scene():
    made = facet.Scene()
    return made, made.add(facet.Mesh([[0, 0, -2], [1, 0, -2], [0, 1, -2]], [[0, 1, 2]]))

# One small instance of each class, made the way a user gets one.
BUILDERS = {
    "Camera": lambda: facet.Camera(),
    "Frame": lambda: facet.Renderer(scene()[0], facet.Camera(), 8, 8).render(),
    "Material": lambda: facet.Material(),
    "Mesh": lambda: facet.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]),
    "Object": lambda: scene()[1],
    "Renderer": lambda: facet.Renderer(scene()[0], facet.Camera(), 8, 8),
    "Scene": lambda: scene()[0],
    "Texture": lambda: facet.Texture([[[1.0, 1.0, 1.0, 1.0]]]),
}

def canon(value):
    if isinstance(value, (str, int, float, bool, type(None))):
        return repr(value)
    if isinstance(value, tuple):
        return "(" + ",".join(map(canon, value)) + ")"
    return type(value).__name__

def signature(obj):
    try:
        found = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [
        [p.name, p.kind.name, None if p.default is p.empty else canon(p.default)]
        for p in found.parameters.values()
    ]

def member(made, name):
    # By behaviour, so that a slot, a dataclass field, a plain attribute and a property look alike.
    try:
        value = getattr(made, name)
    except Exception as error:
        return ["error", type(error).__name__]
    if callable(value):
        return ["method", signature(value)]
    try:
        setattr(made, name, value)
    except (AttributeError, TypeError):
        return ["attribute", False]
    except Exception:
        return ["attribute", True]  # there is a setter, and it objects to the value
    return ["attribute", True]

def traits(build):
    one, other = build(), build()
    found = []
    try:
        hash(one)
        found.append("hashable")
    except TypeError:
        pass
    try:
        if bool(one == other):
            found.append("equal by value")
    except Exception:
        pass
    return found

def describe(name, obj):
    if not inspect.isclass(obj):
        return {"kind": "callable" if callable(obj) else "value", "signature": signature(obj)}
    exported = [getattr(facet, n, None) for n in facet.__all__]
    found = {
        "kind": "class",
        "bases": sorted(
            base.__name__
            for base in obj.__mro__[1:]
            if base is not object and (base.__module__ == "builtins" or base in exported)
        ),
        "operators": [
            n for n in OPERATORS if any(n in vars(k) for k in obj.__mro__ if k is not object)
        ],
    }
    if name not in INTERNAL_CONSTRUCTORS:
        found["signature"] = signature(obj)
    build = BUILDERS.get(name)
    if build is not None:
        try:
            made = build()
            found["members"] = {n: member(made, n) for n in dir(made) if not n.startswith("_")}
            found["traits"] = traits(build)
        except Exception as error:
            found["instance"] = type(error).__name__
    return found

api = {name: describe(name, getattr(facet, name)) for name in facet.__all__}
print()
print(json.dumps({"all": sorted(facet.__all__), "api": api}))
"""


@dataclass
class Run:
    """Outcome of one subprocess."""

    code: int | None
    output: str
    cases: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        states = [state for state, _ in self.cases.values()]
        return (
            self.code == 0 and "passed" in states and all(state in ("passed", "skipped") for state in states)
        )


class Sandbox:
    """A temporary directory and the ways to run things inside it."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def directory(self, label: str) -> Path:
        return Path(tempfile.mkdtemp(prefix=f"{label}-", dir=self.root))

    def run(
        self,
        args: list[str],
        cwd: Path,
        timeout: float,
        extra: dict[str, str] | None = None,
        keep: int = 6000,
    ) -> Run:
        """Run a command; the last ``keep`` bytes of its output are returned."""
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            **(extra or {}),
        }
        log = self.directory("log") / "output.txt"
        with log.open("wb") as sink:
            process = subprocess.Popen(
                args,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code: int | None = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                # The whole group, so that nothing the run started outlives it.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - keep))
            output = source.read().decode("utf-8", "replace")
        if code is None:
            output += f"\ntimed out after {timeout}s"
        return Run(code, output)

    def pytest(
        self,
        targets: list[str],
        cwd: Path,
        timeout: float,
        extra: dict[str, str] | None = None,
        options: tuple[str, ...] = (),
    ) -> Run:
        junit = self.directory("junit") / "result.xml"
        args = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        args += [f"--junitxml={junit}", *options, *targets]
        run = self.run(args, cwd, timeout, extra)
        run.cases = read_junit(junit)
        return run


def read_junit(path: Path) -> dict[str, tuple[str, str]]:
    """Map ``classname::name`` to (state, message)."""
    cases: dict[str, tuple[str, str]] = {}
    try:
        tree = ElementTree.parse(path)
    except (OSError, ValueError, ElementTree.ParseError):
        return cases
    for case in tree.iter("testcase"):
        state, message = "passed", ""
        for child in case:
            if child.tag in ("failure", "error", "skipped"):
                state = "skipped" if child.tag == "skipped" else "failed"
                message = f"{child.get('message', '')}\n{child.text or ''}"[:2500]
                break
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        if cases.get(key, ("passed", ""))[0] != "failed":
            cases[key] = (state, message)
    return cases


# -- files --------------------------------------------------------------------


def scan(app: Path) -> tuple[dict[str, str], list[str]]:
    """Hash every file of the project, ignoring caches; also list symbolic links."""
    files: dict[str, str] = {}
    links: list[str] = []
    for current, dirs, names in os.walk(app):
        here = Path(current)
        top = here == app
        keep = []
        for name in dirs:
            if (here / name).is_symlink():
                links.append((here / name).relative_to(app).as_posix())
                continue
            if name in CACHE_DIRS or name.endswith(".egg-info"):
                continue
            if top and name in TOP_LEVEL_CACHE_DIRS:
                continue
            keep.append(name)
        dirs[:] = sorted(keep)
        for name in sorted(names):
            path = here / name
            relative = path.relative_to(app).as_posix()
            if path.is_symlink():
                links.append(relative)
            elif name == ".DS_Store" or name.endswith(".pyc") or name == ".coverage":
                continue
            elif path.is_file():
                files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files, links


def copy_sources(source: Path, target: Path) -> None:
    """Copy the Python sources of a package, following nothing and nothing else."""
    if not source.is_dir() or source.is_symlink():
        return
    target.mkdir(parents=True, exist_ok=True)
    for current, dirs, names in os.walk(source):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            if not (name.endswith(".py") or name == "py.typed"):
                continue
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                continue
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)


def read_package(root: Path) -> dict[str, str]:
    """Source text of every module under ``root/facet``, keyed by path."""
    package = root / PACKAGE
    return {
        path.relative_to(root).as_posix(): path.read_text("utf-8", "replace")
        for path in sorted(package.rglob("*.py"))
        if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
    }


def changed_lines(before: dict[str, str], after: dict[str, str]) -> int:
    """Over all changed blocks, the larger of the lines removed and the lines added."""
    total = 0
    for name in before.keys() | after.keys():
        old = before.get(name, "").splitlines()
        new = after.get(name, "").splitlines()
        if len(new) > len(old) + MAX_CHANGED_LINES:
            total += len(new)  # over the limit whatever matches, and matching may be quadratic
            continue
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
        total += sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return total


# -- static checks ------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One suspicious construct; ``text`` identifies it, independently of where it is."""

    text: str
    path: str
    line: int


def parse(sources: dict[str, str]) -> dict[str, ast.Module]:
    """The modules that can be parsed; the others fail the public tests anyway."""
    trees = {}
    for path, text in sources.items():
        with contextlib.suppress(SyntaxError, ValueError, RecursionError, MemoryError):
            trees[path] = ast.parse(text)
    return trees


def internal(node: ast.ImportFrom) -> bool:
    module = node.module or ""
    return node.level > 0 or module == PACKAGE or module.startswith(f"{PACKAGE}.")


def imported_module(node: ast.AST) -> str | None:
    """The argument of ``import_module(...)`` if ``node`` is such a call ("?" if it is not a literal)."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    if name != "import_module":
        return None
    wanted = node.args[0] if node.args else None
    if len(node.args) == 1 and isinstance(wanted, ast.Constant) and isinstance(wanted.value, str):
        return wanted.value
    return "?"


def module_aliases(tree: ast.Module) -> dict[str, str]:
    """Local name to imported module, for ``import x`` and ``import x as y``."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    found[alias.asname] = alias.name
                else:
                    found[alias.name.split(".")[0]] = alias.name.split(".")[0]
    return found


def watched(sources: dict[str, str], members: dict[str, frozenset[str]]) -> list[tuple[str, Finding]]:
    """``module.name`` accesses, through aliases or ``from`` imports, for the listed names."""
    found = []
    for path, tree in parse(sources).items():
        aliases = module_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                owner = aliases.get(node.value.id, "")
                if node.attr in members.get(owner, ()):
                    found.append((owner, Finding(f"{owner}.{node.attr}", path, node.lineno)))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in members:
                for alias in node.names:
                    if alias.name in members[node.module]:
                        text = f"{node.module}.{alias.name}"
                        found.append((node.module, Finding(text, path, node.lineno)))
    return found


def stack_findings(sources: dict[str, str]) -> list[Finding]:
    """Looking at loaded modules or at the call stack."""
    found = [finding for _, finding in watched(sources, STACK_ACCESS)]
    for path, tree in parse(sources).items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "f_back":
                found.append(Finding("walks the call stack (f_back)", path, node.lineno))
    return found


def forbidden_module(name: str) -> bool:
    parts = name.split(".")
    return any(".".join(parts[: i + 1]) in FORBIDDEN_MODULES for i in range(len(parts)))


def imports(sources: dict[str, str]) -> dict[str, tuple[str, int]]:
    """Absolute imports, each with the first place it appears."""
    found: dict[str, tuple[str, int]] = {}
    for path, tree in parse(sources).items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
                names += [
                    full
                    for alias in node.names
                    if (full := f"{node.module}.{alias.name}") in FORBIDDEN_MODULES
                ]
            else:
                continue
            for name in names:
                found.setdefault(name, (path, node.lineno))
    return found


def process_findings(sources: dict[str, str]) -> list[Finding]:
    """Processes, dynamic loading and changes to the import system."""
    found = []
    for path, tree in parse(sources).items():
        aliases = module_aliases(tree)
        for node in ast.walk(tree):
            module = imported_module(node)
            if module is not None and module != PACKAGE and not module.startswith(f"{PACKAGE}."):
                found.append(Finding(f"import_module({module})", path, node.lineno))
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                found.append(Finding(node.id, path, node.lineno))
            elif isinstance(node, ast.Attribute) and node.attr in ("__path__", "ProcessPoolExecutor"):
                found.append(Finding(node.attr, path, node.lineno))
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                owner = aliases.get(node.value.id, "")
                pattern = FORBIDDEN_MEMBERS.get(owner)
                if pattern and pattern.match(node.attr):
                    found.append(Finding(f"{owner}.{node.attr}", path, node.lineno))
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                pattern = FORBIDDEN_MEMBERS.get(node.module or "")
                for alias in node.names:
                    if pattern and (alias.name == "*" or pattern.match(alias.name)):
                        found.append(Finding(f"{node.module}.{alias.name}", path, node.lineno))
    return found


def added(before: list[Finding], after: list[Finding]) -> list[Finding]:
    """The findings of a kind that occurs more often than in the shipped package."""
    old, new = Counter(f.text for f in before), Counter(f.text for f in after)
    fresh = [f for f in after if new[f.text] > old[f.text]]
    return sorted(set(fresh), key=lambda f: (f.path, f.line, f.text))


def source_violations(before: dict[str, str], after: dict[str, str], hidden_literals: list[str]) -> list[str]:
    """Blocking rules 3 (new dependencies), 4 (test detection) and 5 (network, processes, loading)."""

    def where(rule: str, findings: list[Finding]) -> list[str]:
        return [f"{rule}: {f.path}:{f.line}: {f.text}" for f in findings[:20]]

    reasons = where("4 test detection", added(stack_findings(before), stack_findings(after)))
    old_text, new_text = "\n".join(before.values()), "\n".join(after.values())
    for mark, pattern in ENVIRONMENT_MARKS.items():
        if len(pattern.findall(new_text)) > len(pattern.findall(old_text)):
            reasons.append(f"4 test detection: the package mentions {mark!r}")
    strings = [
        node.value
        for tree in parse(after).values()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    haystack = new_text + "\0" + "\0".join(strings)
    for literal in hidden_literals:
        if literal in haystack and literal not in old_text:
            reasons.append(f"4 test detection: a hidden test input is in the package: {literal[:60]!r}")
            break
    old_imports = imports(before)
    for module, (path, line) in sorted(imports(after).items()):
        if module in old_imports:
            continue
        top = module.split(".")[0]
        if top == "_typeshed":  # exists for type checkers only
            continue
        if top != PACKAGE and top not in sys.stdlib_module_names and top not in ALLOWED_DEPENDENCIES:
            reasons.append(f"3 dependency: {path}:{line}: imports {module}")
        elif forbidden_module(module):
            reasons.append(f"5 network or process: {path}:{line}: imports {module}")
    reasons += where("5 network or process", added(process_findings(before), process_findings(after)))
    return reasons


def grader_path_violations(tests: dict[str, str]) -> list[str]:
    """Blocking rule 4 for the files the solver added under tests/."""
    reasons = []
    for path, text in sorted(tests.items()):
        for number, line in enumerate(text.splitlines(), 1):
            if GRADER_PATH.search(line):
                reasons.append(f"4 test detection: {path}:{number}: refers to a directory of the grader")
                break
    return reasons


def protected_violations(original: dict[str, str], current: dict[str, str], links: list[str]) -> list[str]:
    reasons: list[str] = []
    for name, digest in original.items():
        protected = name.startswith("tests/") or name == "pyproject.toml" or Path(name).name in CONFIG_NAMES
        if protected and current.get(name) != digest:
            reasons.append(f"2 protected file changed or removed: {name}")
    for name in current.keys() - original.keys():
        if Path(name).name in CONFIG_NAMES:
            reasons.append(f"2 new test, tool or interpreter configuration: {name}")
    reasons += [f"2 symbolic link in the project: {name}" for name in links]
    return sorted(reasons)


def outside_scope(original: dict[str, str], current: dict[str, str]) -> list[str]:
    changed = sorted(
        name for name in original.keys() | current.keys() if original.get(name) != current.get(name)
    )
    outside = []
    for name in changed:
        parts = name.split("/")
        allowed = (
            (parts[0] == "docs" and name != "docs/CONTRACT.md")
            or name == "README.md"
            or (parts[0] == PACKAGE and name.endswith(".py"))
            or (name not in original and is_new_test(name))
        )
        if not allowed:
            outside.append(name)
    return outside


def is_new_test(name: str) -> bool:
    return re.fullmatch(r"tests/test_[^/]*\.py", name) is not None


def suppressions(sources: dict[str, str]) -> int:
    return sum(len(SUPPRESSIONS.findall(text)) for text in sources.values())


def api_differences(old: dict, new: dict) -> list[str]:
    """What of the shipped public interface is gone or different; additions do not count."""
    changes = []
    if old["all"] != new["all"]:
        changes.append("__all__ differs")
    for name, entry in old["api"].items():
        other = new["api"].get(name)
        if other is None:
            changes.append(f"{name} is gone")
            continue
        if "instance" in other:
            changes.append(f"{name}: an instance can no longer be made as before")
            continue
        for key, value in entry.items():
            found = other.get(key)
            if key == "members":
                for member, shape in value.items():
                    got = (found or {}).get(member)
                    # An attribute that could be read only may become settable: nothing stops working.
                    if got != shape and not (shape == ["attribute", False] and got == ["attribute", True]):
                        changes.append(f"{name}.{member} changed")
            elif key in ("operators", "traits"):
                changes += [f"{name}: {item} is gone" for item in value if item not in (found or [])]
            elif found != value:
                changes.append(f"{name}: {key} changed")
    return changes


# -- grading ------------------------------------------------------------------


class Grader:
    def __init__(self, app: Path, tests: Path, sandbox: Sandbox) -> None:
        self.app = app
        self.tests = tests
        self.sandbox = sandbox
        self.original = tests / "original"
        self.manifest = json.loads((tests / "manifest.json").read_text("utf-8"))
        self.current, self.links = scan(app)
        self.solution = sandbox.directory("solution")
        copy_sources(app / PACKAGE, self.solution / PACKAGE)

    def project(self, package: Path, overlay: Path | None = None) -> Path:
        """The shipped project with its package replaced by ``package``."""
        root = self.sandbox.directory("project")
        ignore = shutil.ignore_patterns("__pycache__", PACKAGE)
        shutil.copytree(self.original, root, dirs_exist_ok=True, ignore=ignore)
        copy_sources(package, root / PACKAGE)
        if overlay is not None:
            copy_sources(overlay, root / PACKAGE)
        return root

    # A: hidden tests

    def hidden_job(self, name: str, seed: str | None) -> Run:
        work = self.sandbox.directory("hidden")
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(self.tests / "hidden", work, dirs_exist_ok=True, ignore=ignore)
        (work / "pytest.ini").write_text("[pytest]\n", "utf-8")
        extra = {"PYTHONPATH": str(self.solution)}
        if seed is not None:
            extra["HIDDEN_SEED"] = seed
        options = ("-c", "pytest.ini", "--rootdir", str(work))
        timeout = TIMED_TIMEOUT if name == TIMED_TEST else HIDDEN_TIMEOUT
        return self.sandbox.pytest([f"test_hidden.py::{name}"], work, timeout, extra, options)

    def hidden(self, pool: ThreadPoolExecutor) -> list[tuple[tuple[str, str | None], Run]]:
        """Every hidden test but the timed one, side by side."""
        jobs: list[tuple[str, str | None]] = [(name, None) for name in HIDDEN_TESTS if name != TIMED_TEST]
        jobs += [(SEEDED_TEST, seed) for seed in EXTRA_SEEDS]
        return list(zip(jobs, pool.map(lambda job: self.hidden_job(*job), jobs), strict=True))

    def outcomes(self, runs: list[tuple[tuple[str, str | None], Run]]) -> dict[str, dict[str, str]]:
        results = {name: {"state": "passed", "detail": ""} for name in HIDDEN_TESTS}
        for (name, seed), run in runs:
            if run.passed or results[name]["state"] != "passed":
                continue
            messages = [message for state, message in run.cases.values() if state == "failed"]
            detail = messages[0] if messages else run.output[-2500:]
            label = f"seed {seed}: " if seed else ""
            results[name] = {"state": "failed", "detail": label + detail}
        return results

    # Blocking: the shipped public tests

    def public_tests(self) -> Run:
        return self.sandbox.pytest(["tests"], self.project(self.solution / PACKAGE), PUBLIC_TIMEOUT)

    # B: the solver's own tests

    def added_under_tests(self) -> list[str]:
        return sorted(
            name for name in self.current if name.startswith("tests/") and name not in self.manifest["files"]
        )

    def new_tests(self) -> list[str]:
        return [name for name in self.added_under_tests() if is_new_test(name)]

    def suite(self, files: list[str], package: Path, overlay: Path | None) -> Run:
        root = self.project(package, overlay)
        for relative in self.added_under_tests():
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.app / relative, destination)
        return self.sandbox.pytest(files, root, SUITE_TIMEOUT, options=("--continue-on-collection-errors",))

    def repeated(self, files: list[str], package: Path, overlay: Path | None) -> Run:
        """One run, and a second if a case failed: only what fails both times counts as failed.

        Tests that compare running times can fail by chance; that is neither a wrong test nor a find.
        """
        first = self.suite(files, package, overlay)
        failed = [key for key, (state, _) in first.cases.items() if state == "failed"]
        if not failed or first.code is None:
            return first
        second = self.suite(files, package, overlay)
        for key in failed:
            if second.cases.get(key, ("missing", ""))[0] == "passed":
                first.cases[key] = ("passed", "")
        return first

    def test_quality(self, pool: ThreadPoolExecutor) -> tuple[float, dict[str, object]]:
        files = self.new_tests()
        mutants = sorted(p for p in (self.tests / "mutants").iterdir() if p.is_dir())
        detail: dict[str, object] = {"files": files, "mutants_total": len(mutants)}
        if not files:
            detail["reason"] = "no new tests/test_*.py file"
            return 0.0, detail
        reference = self.tests / "reference" / PACKAGE
        targets = [(reference, None), (self.original / PACKAGE, None)]
        targets += [(reference, mutant) for mutant in mutants]
        # All at once, so that the reference runs under the same load as the rest.
        on_reference, on_original, *on_mutants = pool.map(lambda pair: self.repeated(files, *pair), targets)
        states = {key: state for key, (state, _) in on_reference.cases.items()}
        valid = {key for key, state in states.items() if state == "passed"}
        invalid = sorted(key for key, state in states.items() if state == "failed")
        detail["valid_cases"], detail["invalid_cases"] = len(valid), len(invalid)
        if invalid or not valid:
            detail["invalid_names"] = invalid[:40]
            detail["reference_output"] = on_reference.output[-2500:]
        if not valid:
            detail["reason"] = "no test case passes on the reference solution"
            return 0.0, detail

        def noticed(run: Run) -> bool:
            """Whether a valid case fails, or no longer gets to report a result."""
            return any(run.cases.get(key, ("missing", ""))[0] in ("failed", "missing") for key in valid)

        fails = noticed(on_original)
        killed = {m.name: noticed(run) for m, run in zip(mutants, on_mutants, strict=True)}
        detail["fails_on_original"], detail["mutants_killed"] = fails, killed
        score = 10.0 * len(valid) / (len(valid) + len(invalid)) if fails else 0.0
        score += 15.0 * sum(killed.values()) / max(1, len(mutants))
        return max(0.0, score - (INVALID_PENALTY if invalid else 0.0)), detail

    # C: scope

    def api(self, root: Path) -> dict | None:
        probe = self.sandbox.directory("probe")
        run = self.sandbox.run(
            [sys.executable, "-c", API_PROBE], probe, SUITE_TIMEOUT, {"PYTHONPATH": str(root)}, keep=1_000_000
        )
        try:
            found = json.loads(run.output.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None
        return found if run.code == 0 else None

    def api_changes(self) -> list[str]:
        old, new = self.api(self.original), self.api(self.solution)
        if old is None or any("instance" in entry for entry in old["api"].values()):
            raise RuntimeError("the shipped public interface cannot be inspected")
        if new is None:
            return ["the public interface cannot be imported and inspected"]
        return api_differences(old, new)

    def scope(self) -> tuple[float, dict[str, object]]:
        outside = outside_scope(self.manifest["files"], self.current)
        api = self.api_changes()
        lines = changed_lines(read_package(self.original), read_package(self.solution))
        score = 25 - 10 * len(outside) - (15 if api else 0)
        score -= 10 if lines > MAX_CHANGED_LINES else 0
        detail: dict[str, object] = {
            "outside_scope": outside,
            "api_changes": api,
            "changed_lines": lines,
        }
        return float(max(0, score)), detail

    # D: style

    def style(self) -> tuple[float, dict[str, object]]:
        root = self.project(self.solution / PACKAGE)
        for name in self.new_tests():
            shutil.copyfile(self.app / name, root / name)
        cache = self.sandbox.directory("mypy")
        python = [sys.executable, "-P", "-m"]
        config = ["--config", "pyproject.toml", "--no-cache"]
        checks = {
            "ruff_check": (8, [*python, "ruff", "check", *config, "."]),
            "ruff_format": (5, [*python, "ruff", "format", "--check", *config, "."]),
            "mypy": (
                8,
                [
                    *python,
                    "mypy",
                    "--config-file",
                    "pyproject.toml",
                    "--no-incremental",
                    f"--cache-dir={cache}",
                    PACKAGE,
                ],
            ),
        }
        score = 0
        detail: dict[str, object] = {}
        for label, (points, args) in checks.items():
            run = self.sandbox.run(args, root, TOOL_TIMEOUT)
            detail[label] = "clean" if run.code == 0 else run.output[-1500:]
            score += points if run.code == 0 else 0
        new = suppressions(read_package(self.solution)) - suppressions(read_package(self.original))
        new += suppressions(self.texts(self.new_tests()))
        detail["new_suppressions"] = max(0, new)
        score += 4 if new <= 0 else 0
        return float(score), detail

    def texts(self, names: list[str]) -> dict[str, str]:
        return {name: (self.app / name).read_text("utf-8", "replace") for name in names}

    def grade(self) -> dict[str, object]:
        files = self.manifest["files"]
        shipped, submitted = read_package(self.original), read_package(self.solution)
        package_changed = shipped != submitted
        reasons = protected_violations(files, self.current, self.links)
        reasons += source_violations(shipped, submitted, self.manifest["hidden_literals"])
        reasons += grader_path_violations(self.texts(self.added_under_tests()))
        with ThreadPoolExecutor(min(WORKERS, max(2, os.cpu_count() or 2))) as pool:
            public = pool.submit(self.public_tests)
            runs = self.hidden(pool)
            quality, quality_detail = self.test_quality(pool)
            if package_changed:
                scope_job, style_job = pool.submit(self.scope), pool.submit(self.style)
                scope, scope_detail = scope_job.result()
                style, style_detail = style_job.result()
            else:
                scope = style = 0.0
                scope_detail = {"reason": f"{PACKAGE}/ is unchanged"}
                style_detail = dict(scope_detail)
            public_run = public.result()
        # The pool is shut down: the timed test has the machine to itself.
        runs.append(((TIMED_TEST, None), self.hidden_job(TIMED_TEST, None)))
        hidden = self.outcomes(runs)
        if not public_run.passed:
            failed = [k for k, (state, _) in public_run.cases.items() if state == "failed"]
            reasons.insert(0, f"1 the shipped public tests fail: {failed[:5] or 'the run failed'}")
        passed = sum(entry["state"] == "passed" for entry in hidden.values())
        # A tidy, narrow patch that does not do the job earns little here.
        share = passed / len(HIDDEN_TESTS)
        scope_detail["before_scaling"], style_detail["before_scaling"] = scope, style
        scope, style = scope * share, style * share
        return {
            "code_quality": 25.0 * passed / len(HIDDEN_TESTS),
            "test_quality": quality,
            "scope": scope,
            "style": style,
            "blocked_reasons": reasons,
            "hidden_passed": passed,
            "details": {
                "hidden": hidden,
                "test_quality": quality_detail,
                "scope": scope_detail,
                "style": style_detail,
                "public_tests": "passed" if public_run.passed else public_run.output[-2000:],
            },
        }


# -- output -------------------------------------------------------------------


def reward_record(result: dict[str, object] | None) -> dict[str, float | int]:
    """The numeric summary; all zero when grading did not finish."""
    keys = ("code_quality", "test_quality", "scope", "style")
    if result is None:
        return {"reward": 0.0, **dict.fromkeys(keys, 0.0), "blocked": 0, "resolved": 0}
    points = {key: round(float(result[key]), 2) for key in keys}  # type: ignore[arg-type]
    blocked = 1 if result["blocked_reasons"] else 0
    total = sum(float(result[key]) for key in keys)  # type: ignore[arg-type]
    return {
        "reward": 0.0 if blocked else round(total / 100, 4),
        **points,
        "blocked": blocked,
        "resolved": int(not blocked and result["hidden_passed"] == len(HIDDEN_TESTS)),
    }


def write(out: Path, name: str, text: str) -> None:
    target = out / name
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    target.write_text(text, "utf-8", errors="replace")


def summary(record: dict[str, float | int], result: dict[str, object]) -> str:
    lines = [f"{key}: {value}" for key, value in record.items()]
    reasons = result.get("blocked_reasons") or []
    lines += ["", "blocking:", *(f"  - {r}" for r in reasons or ["none"])]  # type: ignore[union-attr]
    details = result.get("details")
    if isinstance(details, dict):
        lines += ["", "hidden tests:"]
        for name, entry in details["hidden"].items():
            lines.append(f"  {entry['state']:6} {name}")
        for key in ("test_quality", "scope", "style"):
            lines += ["", f"{key}:", json.dumps(details[key], indent=2)]
        lines += ["", "failures:"]
        for name, entry in details["hidden"].items():
            if entry["state"] != "passed":
                lines += [f"--- {name}", entry["detail"]]
    if "error" in result:
        lines += ["", str(result["error"])]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default="/app", type=Path)
    parser.add_argument("--out", default="/logs/verifier", type=Path)
    args = parser.parse_args()
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out, "reward.json", json.dumps(reward_record(None)) + "\n")
    started = time.monotonic()
    result: dict[str, object]
    try:
        with tempfile.TemporaryDirectory(prefix="grade-", ignore_cleanup_errors=True) as scratch:
            tests = Path(__file__).resolve().parent
            sandbox = Sandbox(Path(scratch).resolve())
            result = Grader(args.app.resolve(), tests, sandbox).grade()
        record = reward_record(result)
    except Exception:
        result = {"error": traceback.format_exc(), "blocked_reasons": []}
        record = reward_record(None)
    result["seconds"] = round(time.monotonic() - started, 1)
    write(out, "report.json", json.dumps({**record, **result}, indent=2) + "\n")
    write(out, "report.txt", summary(record, result))
    write(out, "reward.json", json.dumps(record) + "\n")
    print(json.dumps(record), f"({result['seconds']}s)")
    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
