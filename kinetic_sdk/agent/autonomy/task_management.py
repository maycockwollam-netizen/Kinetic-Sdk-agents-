"""#198 — Autonomous Task Management engine (advisory; uses Agent Core lifecycle)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

__all__ = ["TaskManagement", "TaskPriority", "TaskState"]


class TaskPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True)
class TaskState:
    task_id: str
    priority: str = TaskPriority.MEDIUM.value
    progress: float = 0.0
    dependency_count: int = 0
    stale: bool = False
    blocked: bool = False
    deadline_monotonic: float | None = None
    resource_budget: dict[str, float] = field(default_factory=dict)


class TaskManagement:
    """Prioritises, tracks progress, detects stale/blocked tasks. Never executes."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskState] = {}

    def upsert(self, state: TaskState) -> None:
        self._tasks[state.task_id] = state

    def prioritize(self) -> list[str]:
        order = sorted(
            self._tasks.values(),
            key=lambda t: (_prio(t.priority), -t.progress, t.deadline_monotonic or float("inf")),
        )
        return [t.task_id for t in order]

    def progress(self, task_id: str, delta: float) -> TaskState | None:
        st = self._tasks.get(task_id)
        if st is None:
            return None
        updated = TaskState(task_id=task_id, priority=st.priority,
                            progress=min(1.0, max(0.0, st.progress + delta)),
                            dependency_count=st.dependency_count, stale=st.stale, blocked=st.blocked,
                            deadline_monotonic=st.deadline_monotonic, resource_budget=dict(st.resource_budget))
        self._tasks[task_id] = updated
        return updated

    def cancel(self, task_id: str) -> bool:
        return self._tasks.pop(task_id, None) is not None

    def stale_tasks(self, now: float, threshold_s: float) -> list[str]:
        return [tid for tid, st in self._tasks.items() if st.stale]

    def blocked_tasks(self, deps_ok: dict[str, bool]) -> list[str]:
        return [tid for tid, st in self._tasks.items() if not deps_ok.get(tid, True)]

    def within_budget(self, usage: dict[str, float] | None = None) -> list[str]:
        usage = usage or {}
        return [tid for tid, st in self._tasks.items()
                if all(usage.get(k, 0.0) <= cap for k, cap in st.resource_budget.items())]


def _prio(p: str) -> int:
    return {"low": 3, "medium": 2, "high": 1, "critical": 0}.get(p, 2)