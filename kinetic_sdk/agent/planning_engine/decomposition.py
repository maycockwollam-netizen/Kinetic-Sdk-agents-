"""M1 — Advanced task decomposition.

Splits a goal into a bounded hierarchy of tasks/subtasks and flattens it into
the Agent Core ``TaskPlan``. Heuristic + deterministic; the hierarchy depth and
fan-out are capped so decomposition can never run away.
"""

from __future__ import annotations

import re

from kinetic_sdk.agent.intelligence.goal import GoalUnderstandingResult
from kinetic_sdk.agent.planning_engine.models import (
    DecompositionResult,
    TaskNode,
)
from kinetic_sdk.agent.task import TaskPlan, TaskStep, new_task_plan

__all__ = ["DecompositionError", "TaskDecomposer", "flatten_to_plan"]

_SENT = re.compile(r"(?<=[.!?])\s+")


class DecompositionError(ValueError):
    """A plan/definition could not be decomposed safely."""


class TaskDecomposer:
    """Deterministic decomposer: goal -> {phases -> tasks -> subtasks}."""

    def __init__(self, max_depth: int = 4, max_children: int = 8) -> None:
        if max_depth < 1 or max_children < 1:
            raise ValueError("max_depth/max_children must be positive")
        self.max_depth = max_depth
        self.max_children = max_children

    def decompose(
        self, task: str, tools: list[dict] | None = None, goal: GoalUnderstandingResult | None = None
    ) -> DecompositionResult:
        sentences = [s.strip() for s in _SENT.split(task) if s.strip()]
        if not sentences:
            raise DecompositionError("cannot decompose an empty task")
        if len(sentences) == 1:
            # single actionable sentence => one node; split by conjunction if long.
            nodes = (TaskNode(id="task-0", title=sentences[0], leaf=True,
                              completion_criteria=sentences[0]),)
            return DecompositionResult(nodes=nodes, depth=1, message="single-task")
        # multi-sentence task => first is the goal/phase, rest become tasks.
        given = sentences[: self.max_children]
        tasks: list[TaskNode] = []
        for i, s in enumerate(given[1:], start=1):
            children = self._split_subtasks(s, i)
            tasks.append(TaskNode(id=f"task-{i}", title=s, children=tuple(children)))
        root = TaskNode(id="task-0", title=given[0].strip(), children=tuple(tasks))
        return DecompositionResult(nodes=(root,), depth=2, message="phased")

    def _split_subtasks(self, sentence: str, index: int) -> tuple[TaskNode, ...]:
        words = len(re.findall(r"[a-z]+", sentence.lower()))
        if words < 20 or self.max_depth < 3:
            return ()
        halves = sentence.split(", ")
        if len(halves) < 2:
            halves = _SENT.split(sentence)
        chosen = [h.strip() for h in halves if h.strip()][: self.max_children]
        return tuple(
            TaskNode(id=f"task-{index}.{j}", title=h, leaf=True) for j, h in enumerate(chosen)
        )


def flatten_to_plan(result: DecompositionResult, *, goal: str) -> TaskPlan:
    """Flatten a decomposition hierarchy into a ready ``TaskPlan``.

    Stable step ids derive from node ids; parent-child ownership is recorded in
    step ``metadata``; intra-node ``depends_on`` is preserved so the task
    lifecycle's dependency gating applies unchanged. A parent step precedes its
    children (children depend on the parent), matching execution order.
    """
    if not result.nodes:
        raise DecompositionError("decomposition produced no nodes")
    steps: list[TaskStep] = []
    declared: set[str] = set()

    def _walk(node: TaskNode, extra_deps: tuple[str, ...] = ()) -> None:
        nonlocal steps
        deps = _resolve_deps(node, declared)
        if extra_deps:
            deps = tuple(dict.fromkeys((*deps, *extra_deps)))
        steps.append(
            TaskStep(
                step_id=node.id,
                title=node.title,
                depends_on=deps,
                tool=None,
                metadata={
                    "parent": node.parent or "",
                    "leaf": node.is_leaf,
                    "completion_criteria": node.completion_criteria,
                    "plan_engine": "advanced",
                },
            )
        )
        declared.add(node.id)
        for child in node.children:
            _walk(child, extra_deps=(node.id,))

    for root in result.nodes:
        _walk(root)
    return new_task_plan(goal=goal, steps=steps)


def _resolve_deps(node: TaskNode, declared: set[str]) -> tuple[str, ...]:
    return tuple(d for d in node.depends_on if d in declared)