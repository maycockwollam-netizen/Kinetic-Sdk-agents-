"""Engine-based architecture governance tests (Phase 1).

These tests are not feature tests: they cannot be satisfied by changing
behaviour. They enforce the repository's engine-boundary rules, frozen in
``tests/data/architecture_baseline.json``:

* ``test_no_new_circular_dependencies`` — the set of circular components
  (strongly connected components) on the **import-time** graph (top-level
  import statements only) must not grow. Deferred/typing-only imports do not
  create rings and are excluded. Removing a cycle is celebrated; the dataset
  is a *maximum*, not a contract.
* ``test_no_new_cross_engine_internal_imports`` — the set of files importing
  another package's internal submodule is frozen to the recorded baseline.
  Removing coupling (shrinking the set) is encouraged.
* ``test_public_api_stability`` — the root ``kinetic_sdk.__all__`` is pinned
  exactly; every package ``__all__`` must remain a superset of the baseline
  (no public names removed).

Regenerate the baseline ONLY for a deliberate architecture change (run
``python scripts/generate_architecture_baseline.py`` and review the JSON diff).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_FILE = ROOT / "tests" / "data" / "architecture_baseline.json"
GOVERNANCE = ROOT / "scripts" / "architecture_governance.py"


def _load_governance():
    spec = importlib.util.spec_from_file_location("architecture_governance", GOVERNANCE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gov = _load_governance()
baseline = json.loads(BASELINE_FILE.read_text())


def _current_scc_set(edges) -> set[frozenset[str]]:
    return {frozenset(c) for c in gov.find_sccs(edges)}


def _baseline_scc_set() -> set[frozenset[str]]:
    return {frozenset(c) for c in baseline["sccs"]}


def test_no_new_circular_dependencies():
    edges = gov.build_runtime_graph()  # import-time (top-level) edges only
    current = _current_scc_set(edges)
    known = _baseline_scc_set()
    new_cycles = current - known
    assert not new_cycles, (
        "New circular dependency detected between top-level packages: "
        f"{sorted(sorted(c) for c in new_cycles)}. Remove it, or — only for a "
        "deliberate architecture change — regenerate the baseline and document "
        "the new cycle."
    )


def test_no_new_cross_engine_internal_imports():
    _, cross = gov.build_graph()
    current = set(cross)
    known = set(baseline["cross_engine_internal_imports"])
    new_imports = current - known
    assert not new_imports, (
        "New cross-engine internal import(s) detected (file importing another "
        "package's submodule). Any via a public API instead:\n"
        + "\n".join(f"  - {x}" for x in sorted(new_imports))
    )


def test_public_api_root_all_is_stable():
    current = gov.collect_public_api()
    root_all = sorted(set(current.get("<root>", [])))
    known_root = sorted(set(baseline["public_api"]["<root>"]))
    assert root_all == known_root, (
        "kinetic_sdk.__all__ must stay in sync with the baseline. Removed or "
        "renamed public names are breaking changes: "
        f"removed={set(known_root) - set(root_all)} "
        f"added={set(root_all) - set(known_root)}"
    )


def test_public_api_package_all_superset():
    current = gov.collect_public_api()
    known = baseline["public_api"]
    removed: dict[str, list[str]] = {}
    for pkg, names in known.items():
        if pkg == "<root>":
            continue
        cur = set(current.get(pkg, []))
        gone = set(names) - cur
        if gone:
            removed[pkg] = sorted(gone)
    assert not removed, (
        "Public names removed from package __all__ (backward-compatibility "
        "break). Re-export them or keep them:\n"
        + "\n".join(f"  {pkg}: {n}" for pkg, n in sorted(removed.items()))
    )


def test_baseline_file_is_current():
    """The committed baseline must match a fresh scan of the source tree.

    Ensures developers regenerate the snapshot when they touch the engine
    graph, so the governance tests cannot silently go stale.
    """
    current = gov.snapshot()
    current["sccs"] = sorted(current["sccs"])
    assert current == baseline, (
        "tests/data/architecture_baseline.json is out of date. Run "
        "`python scripts/generate_architecture_baseline.py`, review the diff, "
        "and commit the updated snapshot."
    )