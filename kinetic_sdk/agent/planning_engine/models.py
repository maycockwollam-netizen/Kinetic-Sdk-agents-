"""Shared models for the advanced planning engine (PR #192).

Pure, runtime-agnostic. These describe *how to plan* without re-implementing
the task lifecycle (Agent Core still owns TaskPlan/TaskStep execution).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "ConstraintKind",
    "ConstraintScope",
    "ConstraintViolation",
    "DependencyEdge",
    "DecompositionContext",
    "DecompositionResult",
    "ExecutionGroup",
    "GroupKind",
    "ParallelEligibility",
    "PlanReadiness",
    "PlanVerificationFinding",
    "TaskNode",
    "VerificationSeverity",
    "plan_id",
]

import uuid


def plan_id() -> str:
    return "kin-plan-" + uuid.uuid4().hex


# --------------------------- decomposition ---------------------------


@dataclass(frozen=True)
class DecompositionContext:
    """Inputs for decomposition (goal text + optional tools)."""

    task: str
    tools: list[dict[str, Any]] = field(default_factory=list)
    max_depth: int = 4
    max_children: int = 8


@dataclass(frozen=True)
class TaskNode:
    """One node in the hierarchical task tree."""

    id: str
    title: str
    children: tuple["TaskNode", ...] = ()
    depends_on: tuple[str, ...] = ()
    leaf: bool = False
    completion_criteria: str = ""
    constraints: tuple[str, ...] = ()
    parent: str | None = None

    @property
    def is_leaf(self) -> bool:
        return self.leaf or not self.children

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "children": [c.to_dict() for c in self.children],
            "depends_on": list(self.depends_on),
            "leaf": self.leaf,
            "completion_criteria": self.completion_criteria,
            "constraints": list(self.constraints),
        }


@dataclass(frozen=True)
class DecompositionResult:
    nodes: tuple[TaskNode, ...]
    depth: int
    message: str = ""

    @property
    def leaf_count(self) -> int:
        def _count(n: TaskNode) -> int:
            return sum(_count(c) for c in n.children) if n.children else 1

        return sum(_count(n) for n in self.nodes)


# --------------------------- dependency graph ---------------------------


class DependencyEdge(str, Enum):
    FINISH_TO_START = "finish_to_start"
    START_TO_START = "start_to_start"
    FINISH_TO_FINISH = "finish_to_finish"


@dataclass(frozen=True)
class Dependency:
    source: str
    target: str
    edge_type: DependencyEdge = DependencyEdge.FINISH_TO_START


# --------------------------- parallel ---------------------------


@dataclass(frozen=True)
class ExecutionGroup:
    step_ids: tuple[str, ...]
    kind: str  # "sequential" | "parallel"

    def to_dict(self) -> dict[str, Any]:
        return {"step_ids": list(self.step_ids), "kind": self.kind}


class GroupKind(str, Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"


@dataclass(frozen=True)
class ParallelEligibility:
    a: str
    b: str
    allowed: bool = True
    reasons: tuple[str, ...] = ()


# --------------------------- constraints ---------------------------


class ConstraintKind(str, Enum):
    TIME = "time"
    DEADLINE = "deadline"
    COST = "cost"
    RESOURCE = "resource"
    TOOL = "tool"
    DEPENDENCY = "dependency"
    EXECUTION = "execution"
    CONTEXT = "context"
    POLICY = "policy"
    USER = "user"


class ConstraintScope(str, Enum):
    PLAN = "plan"
    STEP = "step"
    RESOURCE = "resource"


@dataclass(frozen=True)
class PlanningConstraint:
    kind: ConstraintKind
    priority: str  # "hard" | "soft"
    description: str
    scope: ConstraintScope = ConstraintScope.PLAN
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConstraintViolation:
    constraint: PlanningConstraint
    message: str
    step_ids: tuple[str, ...] = ()

    @property
    def is_hard(self) -> bool:
        return self.constraint.priority == "hard"


# --------------------------- verification ---------------------------


class VerificationSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKING = "blocking"


class PlanReadiness(str, Enum):
    READY = "ready"
    READY_WITH_WARNINGS = "ready_with_warnings"
    NEEDS_REVISION = "needs_revision"
    NEEDS_CLARIFICATION = "needs_clarification"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class PlanVerificationFinding:
    severity: VerificationSeverity
    message: str
    step_ids: tuple[str, ...] = ()
    related_dependencies: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity.value,
            "message": self.message,
            "step_ids": list(self.step_ids),
            "related_dependencies": list(self.related_dependencies),
        }