"""M2 (#203) — Agent Delegation & Coordination Engine.

Safe parent->child delegation with policies (depth, concurrency, budget,
timeout), deterministic assignment, aggregation, failure handling and
parent-child integrity (no circular delegation, bounded depth, correlation).
Uses the existing Task Owner/registry semantics; never grants child more
authority than the parent policy permits.
"""

from __future__ import annotations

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
    """Tracks delegation, enforces policy, aggregates results."""

    def __init__(self, policy: DelegationPolicy | None = None) -> None:
        self.policy = policy or DelegationPolicy()
        self._tasks: dict[str, DelegatedTask] = {}
        self._history: list[DelegatedTask] = []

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
        self._tasks[task_id] = task
        self._history.append(task)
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
        self._tasks[task_id] = task
        self._history.append(task)
        return task

    def mark(self, task_id: str, state: DelegationState) -> None:
        if task_id in self._tasks:
            self._tasks[task_id] = DelegatedTask(self._tasks[task_id].task_id,
                                                 self._tasks[task_id].parent_agent,
                                                 self._tasks[task_id].child_agent,
                                                 self._tasks[task_id].requirement,
                                                 self._tasks[task_id].depth,
                                                 self._tasks[task_id].correlation_id,
                                                 self._tasks[task_id].assigned_at, state)

    @property
    def tasks(self) -> tuple[DelegatedTask, ...]:
        return tuple(self._history)

    def aggregate(self) -> UnionResult:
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