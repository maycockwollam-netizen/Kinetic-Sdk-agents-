"""M5 — Plan optimization (deterministic candidate generation + scoring)."""

from __future__ import annotations

from dataclasses import dataclass, field

from kinetic_sdk.agent.planning_engine.constraints import (
    ConstraintEvaluation,
    ConstraintEvaluator,
)
from kinetic_sdk.agent.planning_engine.graph import PlanningGraph
from kinetic_sdk.agent.planning_engine.models import PlanningConstraint
from kinetic_sdk.agent.task import TaskPlan

__all__ = ["OptimizationResult", "PlanOptimizer"]


@dataclass(frozen=True)
class OptimizationResult:
    selected: TaskPlan
    score: float
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (label, why)

    def to_dict(self) -> dict[str, object]:
        return {"selected": self.selected.to_dict(), "score": self.score, "rejected": list(self.rejected)}


class PlanOptimizer:
    """Scores plans on makespan (critical path) + parallel coverage.

    Deterministic: given identical plans/config it produces identical scores.
    It never violates hard constraints (a violating candidate is rejected).
    """

    def __init__(
        self,
        *,
        parallelism_weight: float = 0.4,
        makespan_weight: float = 0.6,
        max_concurrency: int = 4,
    ) -> None:
        self.parallelism_weight = parallelism_weight
        self.makespan_weight = makespan_weight
        self.max_concurrency = max_concurrency

    def optimize(
        self,
        candidates: list[TaskPlan],
        constraints: list[PlanningConstraint] | None = None,
        graph_provider: object | None = None,
    ) -> OptimizationResult:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        evaluator = ConstraintEvaluator()
        scored: list[tuple[float, int, TaskPlan]] = []
        rejected: list[tuple[str, str]] = []
        for index, plan in enumerate(candidates):
            ev: ConstraintEvaluation | None = None
            if constraints:
                ev = evaluator.evaluate(plan, constraints)
                if ev.hard_violations:
                    rejected.append((f"candidate-{index}", "; ".join(v.message for v in ev.hard_violations)))
                    continue
            graph = _graph(plan, graph_provider)
            makespan = graph.estimate_makespan()
            parallel = _parallelism(graph, self.max_concurrency)
            score = self.makespan_weight * (1.0 / (1.0 + makespan)) + self.parallelism_weight * parallel
            scored.append((score, index, plan))
        if not scored:
            raise ValueError("all candidates were rejected (hard constraints)")
        scored.sort(key=lambda t: (-t[0], t[1]))
        best_score, _, best = scored[0]
        for score, index, plan in scored[1:]:
            rejected.append((f"candidate-{index}", f"score {score:.3f} < {best_score:.3f}"))
        return OptimizationResult(selected=best, score=round(best_score, 3), rejected=rejected)


def _graph(plan: TaskPlan, provider: object | None) -> PlanningGraph:
    if provider is not None:
        return PlanningGraph.from_plan(plan)
    return PlanningGraph.from_plan(plan)


def _parallelism(graph: PlanningGraph, max_concurrency: int) -> float:
    """Fraction of ready waves that contain two mutually independent steps."""
    del max_concurrency  # inherent to the plan, not the cap
    order = graph.topological_order()
    done: set[str] = set()
    parallel_levels = 0
    total_levels = 0
    pending = list(order)
    while pending:
        ready = [n for n in pending if all(p in done for p in graph.predecessors(n))]
        if not ready:
            break
        total_levels += 1
        independent_pairs = sum(
            1 for i in range(len(ready)) for j in range(i + 1, len(ready))
            if graph.independent_of(ready[i], ready[j])
        )
        if independent_pairs > 0:
            parallel_levels += 1
        for n in ready:
            done.add(n)
            pending.remove(n)
    return (parallel_levels / total_levels) if total_levels else 0.0