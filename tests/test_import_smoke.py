"""Import-time smoke tests guarding the deferred-import cycles (R-3).

The package-level cycles ``agent ↔ replay`` and ``agent ↔ subagent`` are
broken by function/local imports (see ``dependency_graph.md`` §3). This suite
pins the invariant: importing every module in those packages in ONE process
must complete without an ``ImportError`` cycle. If a future refactor turns a
lazy import into a top-level import, this test fails loudly.
"""

from __future__ import annotations

import importlib
import pkgutil

import kinetic_sdk


def _iter_modules(package_name: str):
    package = importlib.import_module(package_name)
    yield package_name
    for _, name, _ispkg in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        yield name


def test_all_agent_modules_import_in_one_process():
    modules = list(_iter_modules("kinetic_sdk.agent"))
    # also pull the cycle partners so the deferred-import invariant holds
    modules += list(_iter_modules("kinetic_sdk.replay"))
    modules += list(_iter_modules("kinetic_sdk.subagent"))
    seen: set[str] = set()
    for name in modules:
        if name in seen:
            continue
        seen.add(name)
        importlib.import_module(name)


def test_root_import_is_stable_and_has_new_public_names():
    assert hasattr(kinetic_sdk, "Agent")
    assert hasattr(kinetic_sdk, "AsyncAgent")
    from kinetic_sdk.agent import (
        CompletionPolicy,
        InMemoryJournal,
        RecoveryCategory,
        StaticTaskPlanner,
        TaskPlan,
    )

    assert CompletionPolicy and InMemoryJournal and RecoveryCategory
    assert StaticTaskPlanner and TaskPlan