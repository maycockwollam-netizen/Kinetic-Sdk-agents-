"""Shared Intelligence context, budgets and correlation (PR #191, M7).

One immutable-style ``IntelligenceContext`` is the SINGLE source of truth all
six engines read/write — engines never clone a divergent context (Part IX.
context consistency). Pure / runtime-agnostic (no asyncio/threading): loop
wiring is thin.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

__all__ = ["IntelligenceBudget", "IntelligenceContext", "new_intelligence_run_id"]


def new_intelligence_run_id() -> str:
    return "kin-intel-" + uuid.uuid4().hex


@dataclass(frozen=True)
class IntelligenceBudget:
    """Hard bounds all engines honour (M2/M6, Part IV.3/VIII.5).

    ``deadline_monotonic`` uses ``time.monotonic``; a value <= 0 disables it.
    ``max_llm_calls``/``max_reasoning_steps``/``max_strategy_transitions``/
    ``max_corrections`` bound the corresponding loops (0 = unlimited).
    """

    max_llm_calls: int = 0
    max_reasoning_steps: int = 0
    max_strategy_transitions: int = 3
    max_corrections: int = 3
    deadline_monotonic: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_llm_calls",
            "max_reasoning_steps",
            "max_strategy_transitions",
            "max_corrections",
        ):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

    def exhausted(self) -> bool:
        if self.deadline_monotonic is not None and self.deadline_monotonic > 0:
            if time.monotonic() >= self.deadline_monotonic:
                return True
        return False


@dataclass
class IntelligenceContext:
    """Shared state of one intelligence process.

    Immutable-ish: engines replace the whole context (never mutate fields of
    another engine) to keep correlation exact. All fields are JSON-safe.
    """

    run_id: str = field(default_factory=new_intelligence_run_id)
    task_id: str = ""
    session_id: str = ""
    step_id: str | None = None
    budget: IntelligenceBudget = field(default_factory=IntelligenceBudget)
    cancelled: bool = False
    data: dict[str, Any] = field(default_factory=dict)  # engine-owned slots

    def is_budget_exhausted(self) -> bool:
        return self.budget.exhausted()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "step_id": self.step_id,
            "budget": {
                "max_llm_calls": self.budget.max_llm_calls,
                "max_reasoning_steps": self.budget.max_reasoning_steps,
                "max_strategy_transitions": self.budget.max_strategy_transitions,
                "max_corrections": self.budget.max_corrections,
                "deadline_monotonic": self.budget.deadline_monotonic,
            },
            "cancelled": self.cancelled,
        }