"""Engine-based architecture governance: dependency analysis (Phase 1).

Pure AST analysis of ``kinetic_sdk/`` used by both the architecture tests
(``tests/test_architecture.py``) and the baseline generator
(``scripts/generate_architecture_baseline.py``). It never imports the SDK,
so it is fast, side-effect free, and runs even when optional extras are absent.

Key terms:
* **top-module** — the first directory under ``kinetic_sdk/`` (or ``<root>``
  for ``kinetic_sdk/__init__.py``). This is the granularity of engine ownership.
* **SCC** — strongly connected component of the top-module import graph; a
  component of size > 1 is a circular dependency.
* **cross-engine internal import** — a file importing
  ``kinetic_sdk.<other>.<sub>`` where ``<other>`` is a different top-module
  AND ``<other>`` is not a shared-contract package. These are the imports the
  engine-boundary rules must keep in check.

**Shared contracts** (``tool``, ``event``, ``secret``, ``verify``) are the
repositories' cross-cutting primitive layers — every engine legitimately drops
down to e.g. ``kinetic_sdk.tool.base`` / ``kinetic_sdk.event.bus``. Imports of
*their* submodules are therefore NOT counted as cross-engine coupling.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import Any

SDK_DIR = Path(__file__).resolve().parent.parent / "kinetic_sdk"

#: Packages that act as cross-cutting contracts, not engines. Submodule imports
#: from these are exempt from the cross-engine rule.
SHARED_CONTRACT_PACKAGES = frozenset({"tool", "event", "secret", "verify"})


def top_module(path: Path) -> str:
    parts = path.relative_to(SDK_DIR).parts
    return "<root>" if len(parts) == 1 else parts[0]


def file_level(path: Path) -> str:
    parts = list(path.relative_to(SDK_DIR).parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts) or "kinetic_sdk"


def _iter_top_level_imports(path: Path):
    """Yield imported kinetic_sdk top-modules from TOP-LEVEL import statements.

    Only imports directly in the module body count as *runtime* edges: they
    execute at import time and can therefore form circular-dependency rings.
    Imports inside functions/``if TYPE_CHECKING``/methods are lazy or typed-only
    and cannot cause an ``ImportError`` cycle.
    """
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "kinetic_sdk":
                    yield parts[1] if len(parts) > 1 else "<root>"
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "kinetic_sdk":
                yield parts[1] if len(parts) > 1 else "<root>"


def build_runtime_graph() -> dict[str, set[str]]:
    """Top-module edges from top-level (import-time) statements only."""
    edges: dict[str, set[str]] = defaultdict(set)
    for path in sorted(SDK_DIR.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        try:
            targets = list(_iter_top_level_imports(path))
        except SyntaxError:
            continue
        src = top_module(path)
        edges[src].update(targets)
    return dict(edges)


def build_graph() -> tuple[dict[str, set[str]], set[str]]:
    """Return (top-module edges, cross-engine internal import strings).

    Edge keys/values are top-module names; the cross set holds strings of the
    form ``"<src_file> -> kinetic_sdk.<target_module>"``. The edge matrix here
    counts ALL imports (including lazy/typing-only ones) for coupling analysis;
    cycle detection uses :func:`build_runtime_graph` instead.
    """
    edges: dict[str, set[str]] = defaultdict(set)
    cross: set[str] = set()

    for path in sorted(SDK_DIR.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        src_top = top_module(path)
        src_file = file_level(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] == "kinetic_sdk":
                        m2 = parts[1] if len(parts) > 1 else "<root>"
                        edges[src_top].add(m2)
                        if (
                            len(parts) >= 3
                            and m2 != src_top
                            and m2 not in SHARED_CONTRACT_PACKAGES
                        ):
                            cross.add(f"{src_file} -> {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                target = None
                if node.module is None:
                    rel = path.relative_to(SDK_DIR)
                    parts = list(rel.parts)
                    if parts[-1] == "__init__.py":
                        parts = parts[:-1]
                    else:
                        parts[-1] = parts[-1][:-3]
                    cur_n = len(parts)
                    target = parts[: cur_n - (node.level - 1)] if cur_n - (node.level - 1) > 0 else []
                    if node.module:
                        target = target + node.module.split(".")
                    if target and target[0] != "kinetic_sdk":
                        target = None
                else:
                    parts = node.module.split(".")
                    if parts[0] == "kinetic_sdk":
                        target = parts
                if target:
                    m2 = target[1] if len(target) > 1 else "<root>"
                    edges[src_top].add(m2)
                    if (
                        len(target) >= 3
                        and m2 != src_top
                        and m2 not in SHARED_CONTRACT_PACKAGES
                    ):
                        cross.add(f"{src_file} -> {'.'.join(target)}")

    return dict(edges), cross


def find_sccs(edges: dict[str, set[str]]) -> list[list[str]]:
    """Tarjan SCC; returns only components of size > 1 (the cycles)."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    onstack: set[str] = set()
    comps: list[list[str]] = []
    _idx = [0]

    def strongconnect(v: str) -> None:
        index[v] = lowlink[v] = _idx[0]
        _idx[0] += 1
        stack.append(v)
        onstack.add(v)
        for w in edges.get(v, set()):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in onstack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                onstack.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                comps.append(sorted(comp))

    for v in list(edges):
        if v not in index:
            strongconnect(v)
    return sorted(comps)


def collect_public_api() -> dict[str, list[str]]:
    """Read ``__all__`` from every ``kinetic_sdk/**/__init__.py`` via AST."""
    api: dict[str, list[str]] = {}
    for path in sorted(SDK_DIR.rglob("__init__.py")):
        rel = path.relative_to(SDK_DIR)
        if len(rel.parts) == 1 and rel.parts[0] == "__init__.py":
            key = "<root>"
        else:
            key = file_level(path)
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "__all__":
                        try:
                            api[key] = [ast.literal_eval(e) for e in node.value.elts]
                        except Exception:
                            pass
    return api


def snapshot() -> dict[str, Any]:
    _, cross = build_graph()
    return {
        "sccs": find_sccs(build_runtime_graph()),
        "cross_engine_internal_imports": sorted(cross),
        "public_api": collect_public_api(),
    }