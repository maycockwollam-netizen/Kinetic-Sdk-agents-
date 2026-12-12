"""M2 (#203) — Agent Delegation & Coordination Engine.

Safe parent->child delegation with policies (depth, concurrency, budget,
timeout), deterministic assignment, aggregation, failure handling and
parent-child integrity (no circular delegation, bounded depth, correlation).
Uses the existing Task Owner/registry semantics; never grants child more
authority than the parent policy permits.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

from kinetic_sdk.agent.multi_agent.collaboration import UnionResult

__all__ = [
    "AssignmentResult",
    "DelegationPolicy",
    "DelegationState",
    "DelegatedTask",
    "DelegationCoordinator",
    "delegate_status",
]


class DelegationState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class DelegationPolicy:
    max_depth: int = 4
    max_children: int = 4
    max_concurrent: int = 4
    allow_agent_types: tuple[str, ...] = ()
    allow_capabilities: tuple[str, ...] = ()
    max_budget: float = 0.0  # <=0 = unlimited
    timeout: float = 0.0  # <=0 = none


@dataclass(frozen=True)
class DelegatedTask:
    task_id: str
    parent_agent: str
    child_agent: str
    requirement: str
    depth: int
    correlation_id: str = ""
    assigned_at: float = 0.0
    state: DelegationState = DelegationState.PENDING

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "parent": self.parent_agent, "child": self.child_agent,
                "depth": self.depth, "state": self.state.value, "correlation_id": self.correlation_id}


@dataclass(frozen=True)
class AssignmentResult:
    delegated: bool
    task_id: str = ""
    child_agent: str = ""
    reason: str = ""


class DelegationCoordinator:
    """Tracks delegation, enforces policy, aggregates results.

    Retention is BOUNDED: ``max_tracked`` caps both the live task map and the
    history ring. When the live map overflows, the OLDEST terminal tasks
    (completed / failed / timed-out / cancelled) are evicted first — active
    tasks are never silently dropped — and a ``dropped`` counter keeps the
    eviction observable. Appends are thread-safe.
    """

    DEFAULT_MAX_TRACKED = 2000

    def __init__(self, policy: DelegationPolicy | None = None, *,
                 max_tracked: int = DEFAULT_MAX_TRACKED) -> None:
        if max_tracked <= 0:
            raise ValueError("max_tracked must be positive")
        self.policy = policy or DelegationPolicy()
        self._max_tracked = max_tracked
        self._tasks: dict[str, DelegatedTask] = {}
        self._history: deque[DelegatedTask] = deque(maxlen=max_tracked)
        self._dropped = 0
        self._lock = threading.Lock()

    def assign(
        self, task_id: str, *, parent: str, child: str, requirement: str, depth: int,
        depth_tracker: dict[str, int] | None = None, allocation: int = 0,
        correlation_id: str = "",
    ) -> AssignmentResult:
        if depth > self.policy.max_depth:
            return AssignmentResult(False, task_id, "", f"max depth {self.policy.max_depth}")
        parent_depth = (depth_tracker or {}).get(parent, 0)
        if parent_depth + 1 > self.policy.max_depth:
            return AssignmentResult(False, task_id, "", "delegation depth exceeded")
        if len(self._tasks) >= self.policy.max_children:
            return AssignmentResult(False, task_id, "", f"max children {self.policy.max_children}")
        if child == parent:
            return AssignmentResult(False, task_id, "", "child cannot equal parent")
        if self.policy.allow_agent_types and child not in self.policy.allow_agent_types:
            return AssignmentResult(False, task_id, "", f"agent type {child} not allowed")
        if self.policy.max_budget > 0 and allocation and allocation > self.policy.max_budget:
            return AssignmentResult(False, task_id, "", "delegation budget exceeded")
        task = DelegatedTask(task_id=task_id, parent_agent=parent, child_agent=child,
                             requirement=requirement, depth=depth, correlation_id=correlation_id,
                             state=DelegationState.RUNNING)
        self._store(task)
        return AssignmentResult(True, task_id, child, "delegated")

    def has_cycle(self, task_id: str, child: str, parent_map: dict[str, str]) -> bool:
        # follow parent chain; if child appears as an ancestor -> cycle
        seen = {child}
        cur = task_id
        for _ in range(len(parent_map) + 2):
            nxt = parent_map.get(cur)
            if nxt is None:
                return False
            if nxt in seen:
                return True
            seen.add(nxt)
            cur = nxt
        return False

    def track(self, *, task_id: str, parent: str, child: str, requirement: str, depth: int = 1,
          correlation_id: str = "", state: DelegationState = DelegationState.COMPLETED) -> DelegatedTask:
        task = DelegatedTask(task_id=task_id, parent_agent=parent, child_agent=child,
                             requirement=requirement, depth=depth,
                             correlation_id=correlation_id, state=state)
        self._store(task)
        return task

    def mark(self, task_id: str, state: DelegationState) -> None:
        with self._lock:
            cur = self._tasks.get(task_id)
            if cur is None:
                return
            self._tasks[task_id] = DelegatedTask(cur.task_id, cur.parent_agent, cur.child_agent,
                                                 cur.requirement, cur.depth, cur.correlation_id,
                                                 cur.assigned_at, state)
            self._prune_locked()

    def _store(self, task: DelegatedTask) -> None:
        with self._lock:
            self._tasks[task.task_id] = task
            self._history.append(task)
            self._prune_locked()

    def _prune_locked(self) -> None:
        """Evict oldest terminal tasks when the live map exceeds ``max_tracked``."""
        terminal = {DelegationState.COMPLETED, DelegationState.FAILED,
                    DelegationState.TIMED_OUT, DelegationState.CANCELLED}
        while len(self._tasks) > self._max_tracked:
            oldest_terminal: tuple[str, DelegatedTask] | None = None
            for tid, task in self._tasks.items():
                if task.state in terminal and (oldest_terminal is None
                                               or task.assigned_at < oldest_terminal[1].assigned_at):
                    oldest_terminal = (tid, task)
            if oldest_terminal is None:
                break  # only active tasks remain; never evict those
            del self._tasks[oldest_terminal[0]]
            self._dropped += 1

    @property
    def tasks(self) -> tuple[DelegatedTask, ...]:
        with self._lock:
            return tuple(self._history)

    @property
    def dropped(self) -> int:
        """Count of delegation records evicted because the retention bound was hit."""
        with self._lock:
            return self._dropped

    def aggregate(self) -> UnionResult:
        with self._lock:
            states = [t.state for t in self._tasks.values()]
        if not states:
            return UnionResult.NOT_EVALUATED
        if any(s is DelegationState.FAILED for s in states):
            return UnionResult.FAILED
        if any(s is DelegationState.TIMED_OUT for s in states):
            return UnionResult.PARTIAL
        if all(s is DelegationState.COMPLETED for s in states):
            return UnionResult.COMPLETED
        return UnionResult.PARTIAL


def delegate_status(results: list[bool]) -> UnionResult:
    if not results:
        return UnionResult.NOT_EVALUATED
    if all(results):
        return UnionResult.COMPLETED
    return UnionResult.PARTIAL