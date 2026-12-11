"""Shared execution context for the Execution Excellence Engine (PR #193).

One object that adaptive execution, verification, tool orchestration and
context intelligence all read/write — engines never clone a divergent copy
(Part 11.2 shared execution context). Pure / runtime-agnostic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

__all__ = ["ExecutionBudget", "ExecutionContext", "new_exec_run_id"]

import uuid


def new_exec_run_id() -> str:
    return "kin-exec-" + uuid.uuid4().hex


@dataclass(frozen=True)
class ExecutionBudget:
    """Deadline / cancellation / budget shared across engines."""

    max_llm_calls: int = 0
    max_adaptations: int = 5
    max_replans: int = 2
    deadline_monotonic: float | None = None

    def exceeded(self) -> bool:
        if self.deadline_monotonic is not None and self.deadline_monotonic > 0:
            if time.monotonic() >= self.deadline_monotonic:
                return True
        return False


@dataclass
class ExecutionContext:
    """Shared, correlated context for one execution."""

    run_id: str = field(default_factory=new_exec_run_id)
    task_id: str = ""
    session_id: str = ""
    step_id: str | None = None
    plan_version: int | None = None
    budget: ExecutionBudget = field(default_factory=ExecutionBudget)
    cancelled: bool = False

    #: engine-owned slots (JSON-safe)
    data: dict[str, Any] = field(default_factory=dict)

    def is_exhausted(self) -> bool:
        return self.budget.exceeded() or self.cancelled