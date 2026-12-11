"""M7 — Advanced planning orchestrator: compose decomposition→...→verify.

Produces a **verified** ``TaskPlan`` (Agent Core owns execution) with an
explanatory report. Integrates with the #191 intelligence goal understanding
(optional) and honours #189 ``ReplanningPolicy`` and #190 recovery via the
plan's ``plan_version`` metadata. Pure / runtime-agnostic.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from kinetic_sdk.agent.planning_engine.constraints import (
    ConstraintEvaluation,
    ConstraintEvaluator,
)
from kinetic_sdk.agent.planning_engine.decomposition import (
    DecompositionResult,
    TaskDecomposer,
    flatten_to_plan,
)
from kinetic_sdk.agent.planning_engine.graph import PlanningGraph
from kinetic_sdk.agent.planning_engine.models import (
    PlanningConstraint,
    PlanReadiness,
)
from kinetic_sdk.agent.planning_engine.optimizer import (
    OptimizationResult,
    PlanOptimizer,
)
from kinetic_sdk.agent.planning_engine.parallel import (
    ParallelPlanner,
    ParallelPlanningResult,
)
from kinetic_sdk.agent.planning_engine.verifier import (
    PlanVerificationResult,
    PlanVerifier,
)
from kinetic_sdk.agent.task import TaskPlan

__all__ = ["AdvancedPlanner", "PlanOutput", "PlanningOrchestrator", "PlanningEventSink"]

PlanningEventSink = Callable[[str, dict[str, Any]], None]


@dataclass
class PlanOutput:
    plan: TaskPlan
    graph: PlanningGraph
    parallel: ParallelPlanningResult
    constraints: ConstraintEvaluation | None = None
    optimized: OptimizationResult | None = None
    verification: PlanVerificationResult = field(default_factory=lambda: PlanVerificationResult(PlanReadiness.BLOCKED))
    decomposition: DecompositionResult | None = None
    plan_version: int = 1
    latency_us: int = 0

    @property
    def ready(self) -> bool:
        return bool(self.verification)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "graph": self.graph.to_dict(),
            "parallel": self.parallel.to_dict(),
            "verification": self.verification.to_dict(),
            "plan_version": self.plan_version,
            "ready": self.ready,
        }


class PlanningOrchestrator:
    """Single entry point for advanced planning."""

    def __init__(
        self,
        *,
        emit: PlanningEventSink | None = None,
        decomposer: TaskDecomposer | None = None,
        parallel: ParallelPlanner | None = None,
        constraints: ConstraintEvaluator | None = None,
        optimizer: PlanOptimizer | None = None,
        verifier: PlanVerifier | None = None,
    ) -> None:
        self._emit = emit or (lambda _e, _p: None)
        self.decomposer = decomposer or TaskDecomposer()
        self.parallel = parallel or ParallelPlanner()
        self.constraints = constraints or ConstraintEvaluator()
        self.optimizer = optimizer or PlanOptimizer()
        self.verifier = verifier or PlanVerifier()

    def plan(
        self,
        task: str,
        *,
        goal: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        constraints: list[PlanningConstraint] | None = None,
        candidates: list[TaskPlan] | None = None,
        risky_steps: set[str] | None = None,
        goal_result: Any | None = None,
        max_depth: int = 4,
    ) -> PlanOutput:
        started = time.perf_counter()
        self._emit("planning.started", {"task": task})
        decomposer = TaskDecomposer(max_depth=max_depth)
        result = decomposer.decompose(task, tools=list(tools or []), goal=goal_result)
        plan = flatten_to_plan(result, goal=goal or task)
        plan = _stamp_version(plan)
        self._emit("planning.decomposed", {"depth": result.depth, "leaves": result.leaf_count})
        graph = PlanningGraph.from_plan(plan)
        gv = graph.validate()
        self._emit("planning.graph_validated", {"ok": gv.ok, "problems": list(gv.problems)})
        parallel = self.parallel.plan(graph)
        self._emit("planning.parallel_groups_created", {"count": len(parallel.groups)})
        constraint_eval = None
        if constraints:
            constraint_eval = self.constraints.evaluate(plan, constraints)
            self._emit("planning.constraint_violation", {"violations": len(constraint_eval.violations)})
        optimized = None
        if candidates and len(candidates) > 1:
            optimized = self.optimizer.optimize(resolve_or_dedup(candidates, plan), constraints)
            plan = optimized.selected
            self._emit("planning.optimized", {"score": optimized.score})
        verification = self.verifier.verify(plan, constraints=constraints, graph=graph,
                                            risky_steps=risky_steps)
        self._emit("planning." + ("verified" if verification.readiness.value.startswith("ready") else "blocked"),
                   {"readiness": verification.readiness.value})
        return PlanOutput(plan=plan, graph=graph, parallel=parallel, constraints=constraint_eval,
                          optimized=optimized, verification=verification, decomposition=result,
                          plan_version=_version(plan), latency_us=int((time.perf_counter() - started) * 1e6))


class AdvancedPlanner:
    """Adapts :class:`PlanningOrchestrator` to the Agent ``TaskPlanner`` protocol.

    Lets ``Agent(..., task_planner=AdvancedPlanner(PlanningOrchestrator()))``
    plan through the advanced engine while the Agent Core executes the
    resulting ``TaskPlan`` unchanged.
    """

    def __init__(self, orchestrator: "PlanningOrchestrator | None" = None) -> None:
        self._orchestrator = orchestrator or PlanningOrchestrator()

    def create_task_plan(self, task: str, tools: list[dict[str, Any]]) -> TaskPlan:
        return self._orchestrator.plan(task, tools=list(tools), goal=task).plan


def resolve_or_dedup(candidates: list[TaskPlan], base: TaskPlan) -> list[TaskPlan]:
    """If the base plan isn't among the candidates (e.g. decomposer path), ensure
    the flat plan is optimizable against real candidates; else return as-is."""
    ids = [c.to_dict().get("task_id") for c in candidates]
    if base.to_dict().get("task_id") not in ids:
        return [base] + candidates
    return candidates


def _stamp_version(plan: TaskPlan) -> TaskPlan:
    from dataclasses import replace
    return replace(plan, metadata={**plan.metadata, "plan_engine": "advanced", "plan_version": 1})


def _version(plan: TaskPlan) -> int:
    return int(plan.metadata.get("plan_version", plan.revision))