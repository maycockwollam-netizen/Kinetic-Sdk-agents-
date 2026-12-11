"""M4 — Constraint-aware planning (hard/soft evaluation)."""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.agent.planning_engine.models import (
    ConstraintViolation,
    PlanningConstraint,
)
from kinetic_sdk.agent.task import TaskPlan

__all__ = ["ConstraintEvaluation", "ConstraintEvaluator"]


@dataclass(frozen=True)
class ConstraintEvaluation:
    violations: tuple[ConstraintViolation, ...] = ()
    satisfied: bool = False

    @property
    def hard_violations(self) -> tuple[ConstraintViolation, ...]:
        return tuple(v for v in self.violations if v.is_hard)


class ConstraintEvaluator:
    """Deterministic evaluation of a plan against planning constraints."""

    def evaluate(self, plan: TaskPlan, constraints: list[PlanningConstraint]) -> ConstraintEvaluation:
        violations: list[ConstraintViolation] = []

        def _weight(c: PlanningConstraint) -> float:
            return float(c.details.get("weight", 1.0))

        def _limit(c: PlanningConstraint) -> float | None:
            return c.details.get("limit")

        def _steps_count(c: PlanningConstraint) -> int:
            if c.scope.value == "step":
                return len(c.details.get("step_ids", []))
            return len(plan.steps)

        for c in constraints:
            violated = False
            msg = ""
            limit = _limit(c)
            if c.kind.value in ("deadline", "cost"):
                est = float(plan.metadata.get("_estimated_cost", _steps_count(c)))
                if limit is not None and est > float(limit):
                    label = "deadline" if c.kind.value == "deadline" else "cost"
                    violated, msg = True, f"estimated {label} {est} exceeds {limit}"
            elif c.kind.value == "resource":
                if c.details.get("required") and not c.details.get("available"):
                    violated, msg = True, f"resource {c.details.get('required')} unavailable"
            elif c.kind.value == "tool":
                if c.details.get("tool") and not c.details.get("available"):
                    violated, msg = True, f"tool {c.details.get('tool')} unavailable"
            elif c.kind.value == "execution":
                if c.details.get("max_steps") is not None and len(plan.steps) > int(c.details["max_steps"]):
                    violated, msg = True, f"{len(plan.steps)} steps exceed {c.details['max_steps']}"
            else:
                # generic/policy/user constraints are only flagged when a flag is set
                if c.details.get("violated"):
                    violated, msg = True, c.description
            if violated:
                step_ids = tuple(str(s) for s in c.details.get("step_ids", []))
                violations.append(ConstraintViolation(c, msg, step_ids))
        return ConstraintEvaluation(violations=tuple(violations),
                                    satisfied=not any(v.is_hard for v in violations))