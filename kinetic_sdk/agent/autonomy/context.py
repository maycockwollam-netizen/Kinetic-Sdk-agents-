"""Shared Phase-1 autonomy execution context (PR #194-#201).

One object the eight engines read/write; deterministic, runtime-agnostic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

__all__ = ["PhaseBudget", "PhaseContext", "new_phase_run_id"]

import uuid


def new_phase_run_id() -> str:
    return "kin-phase-" + uuid.uuid4().hex


@dataclass(frozen=True)
class PhaseBudget:
    max_calls: int = 0
    max_retrieval: int = 20
    deadline_monotonic: float | None = None

    def exceeded(self) -> bool:
        if self.deadline_monotonic is not None and self.deadline_monotonic > 0:
            return time.monotonic() >= self.deadline_monotonic
        return False


@dataclass
class PhaseContext:
    run_id: str = field(default_factory=new_phase_run_id)
    task_id: str = ""
    session_id: str = ""
    budget: PhaseBudget = field(default_factory=PhaseBudget)
    cancelled: bool = False
    data: dict[str, Any] = field(default_factory=dict)