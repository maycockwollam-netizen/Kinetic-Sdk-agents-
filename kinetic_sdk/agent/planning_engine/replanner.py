"""M7 — Partial dynamic replanning (preserve completed steps, keep bounds)."""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.agent.planning_engine.graph import PlanningGraph
from kinetic_sdk.agent.task import ReplanningPolicy, StepStatus, TaskPlan, TaskStep

__all__ = ["ReplanResult", "Replanner"]


@dataclass(frozen=True)
class ReplanResult:
    plan: TaskPlan
    revision: int
    affected: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"revision": self.revision, "affected": list(self.affected),
                "preserved": list(self.preserved), "message": self.message}


class Replanner:
    """Adjusts a plan after a failed step, re-planning ONLY the affected part.

    Completed steps are preserved verbatim; steps downstream of the failure are
    re-planning candidates (marked for re-execution, i.e. reset to READY), other
    steps keep their state. Reuse via ``ReplanningPolicy`` bounds; the caller
    verifies the result before re-executing.
    """

    def __init__(self, policy: ReplanningPolicy | None = None) -> None:
        self.policy = policy or ReplanningPolicy(max_replans=3)

    def adjust(self, plan: TaskPlan, failed_step_id: str, completed_ids: set[str] | None = None) -> ReplanResult:
        graph = PlanningGraph.from_plan(plan)
        affected = sorted(graph.downstream(failed_step_id) | {failed_step_id})
        preserved = [s.step_id for s in plan.steps if s.step_id not in affected]
        completed = set(completed_ids or [s.step_id for s in plan.steps if s.status is StepStatus.COMPLETED])
        new_steps = []
        for step in plan.steps:
            if step.step_id in affected and step.step_id not in completed:
                new_steps.append(TaskStep(step_id=step.step_id, title=step.title,
                                          depends_on=tuple(step.depends_on), status=StepStatus.READY,
                                          tool=step.tool, metadata=dict(step.metadata)))
            elif step.step_id in affected and step.step_id in completed:
                # completed but downstream of a failure => re-verify, keep completed
                new_steps.append(step)
            else:
                new_steps.append(step)
        revision = plan.revision + 1
        new_plan = TaskPlan(task_id=plan.task_id, goal=plan.goal, steps=tuple(new_steps),
                            revision=revision, status=plan.status, created_at=plan.created_at,
                            updated_at=plan.updated_at, correlation_id=plan.correlation_id,
                            metadata={**plan.metadata, "replanned": True, "failed_step": failed_step_id})
        return ReplanResult(plan=new_plan, revision=revision, affected=tuple(affected),
                            preserved=tuple(preserved), message=f"replanned around {failed_step_id}")