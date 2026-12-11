"""M3 — Parallel task planning (safe parallelism analysis).

Pure logic that decides which independent steps may form a parallel group. It
only SUGGESTS groups; the runtime scheduler enforces actual concurrency and
cancellation. ``ToolExecutionRegistry``/idempotency are never bypassed.
"""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.agent.planning_engine.graph import PlanningGraph
from kinetic_sdk.agent.planning_engine.models import ExecutionGroup, ParallelEligibility

__all__ = ["ParallelPlanningResult", "ParallelPlanner", "ParallelPolicy"]


@dataclass(frozen=True)
class ParallelPolicy:
    max_concurrency: int = 4

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")


@dataclass(frozen=True)
class ParallelPlanningResult:
    groups: tuple[ExecutionGroup, ...] = ()
    eligibilities: tuple[ParallelEligibility, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"groups": [g.to_dict() for g in self.groups], "parallel_groups": sum(1 for g in self.groups if g.kind == "parallel")}


def _side_effect_safe(step_id: str, risky: set[str]) -> bool:
    return step_id not in risky


class ParallelPlanner:
    """Level-based scheduler: at each wave, run ready, independent, safe steps."""

    def __init__(self, policy: ParallelPolicy | None = None, risky_steps: set[str] | None = None) -> None:
        self.policy = policy or ParallelPolicy()
        self.risky_steps = risky_steps or set()  # non-idempotent / shared-output steps

    def plan(self, graph: PlanningGraph) -> ParallelPlanningResult:
        order = graph.topological_order()
        done: set[str] = set()
        groups: list[ExecutionGroup] = []
        elig: list[ParallelEligibility] = []
        # precompute all pairs to report eligibility (for tests/diagnostics)
        pairs = [(order[i], order[j]) for i in range(len(order)) for j in range(i + 1, len(order))]
        for a, b in pairs:
            elig.append(self._eligible(graph, a, b))
        pending = list(order)
        while pending:
            # ready = in-degree satisfied (all predecessors done)
            ready = [n for n in pending if all(p in done for p in graph.predecessors(n))]
            seq_only: list[str] = []
            parallel: list[str] = []
            for n in ready:
                if self._must_run_alone(n, graph, done):
                    seq_only.append(n)
                else:
                    parallel.append(n)
            # A batch: first a sequential group for forced-alone steps, then a
            # parallel group for the rest (capped by max_concurrency).
            if seq_only:
                groups.append(ExecutionGroup(tuple(seq_only), kind="sequential"))
                for n in seq_only:
                    done.add(n); pending.remove(n)
            cap = self.policy.max_concurrency
            batch = (parallel[:cap] if parallel else [])
            if batch:
                groups.append(ExecutionGroup(tuple(batch), kind="parallel"))
                for n in batch:
                    done.add(n); pending.remove(n)
            elif not seq_only:
                # nothing ready & nothing raizable => safety fallback
                if not ready:
                    break
        return ParallelPlanningResult(groups=tuple(groups), eligibilities=tuple(elig))

    def _eligible(self, graph: PlanningGraph, a: str, b: str) -> ParallelEligibility:
        reasons: list[str] = []
        if not graph.independent_of(a, b):
            reasons.append("dependency")
        if a in self.risky_steps or b in self.risky_steps:
            reasons.append("non-idempotent or shared-output")
        return ParallelEligibility(a, b, allowed=not reasons, reasons=tuple(reasons))

    def _must_run_alone(self, node: str, graph: PlanningGraph, done: set[str]) -> bool:
        return node in self.risky_steps