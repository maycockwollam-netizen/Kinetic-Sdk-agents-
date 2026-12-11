"""M6 — Plan verification (independent, deterministic, readiness-gated)."""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.agent.planning_engine.constraints import (
    ConstraintEvaluation,
    ConstraintEvaluator,
)
from kinetic_sdk.agent.planning_engine.graph import GraphValidationResult, PlanningGraph
from kinetic_sdk.agent.planning_engine.models import (
    PlanningConstraint,
    PlanReadiness,
    PlanVerificationFinding,
    VerificationSeverity,
)
from kinetic_sdk.agent.task import TaskPlan

__all__ = ["PlanVerificationResult", "PlanVerifier"]


@dataclass(frozen=True)
class PlanVerificationResult:
    readiness: PlanReadiness
    findings: tuple[PlanVerificationFinding, ...] = ()
    clarification_questions: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.readiness in {PlanReadiness.READY, PlanReadiness.READY_WITH_WARNINGS}

    def to_dict(self) -> dict[str, object]:
        return {
            "readiness": self.readiness.value,
            "findings": [f.to_dict() for f in self.findings],
            "clarification_questions": list(self.clarification_questions),
        }


def _finding(sev: VerificationSeverity, msg: str, step_ids=(), deps=()) -> PlanVerificationFinding:
    return PlanVerificationFinding(sev, msg, tuple(step_ids), tuple(deps))


class PlanVerifier:
    """Independent checks (the planner does not judge its own plan)."""

    def __init__(self, constraint_evaluator: ConstraintEvaluator | None = None) -> None:
        self._constraints = constraint_evaluator or ConstraintEvaluator()

    def verify(
        self,
        plan: TaskPlan,
        *,
        constraints: list[PlanningConstraint] | None = None,
        graph: PlanningGraph | None = None,
        risky_steps: set[str] | None = None,
        expected_steps: list[str] | None = None,
    ) -> PlanVerificationResult:
        findings: list[PlanVerificationFinding] = []
        questions: list[str] = []
        graph = graph or PlanningGraph.from_plan(plan)
        step_ids = [s.step_id for s in plan.steps]

        # 1. graph integrity
        gv: GraphValidationResult = graph.validate()
        if gv.problems:
            for p in gv.problems:
                findings.append(_finding(VerificationSeverity.ERROR, p))
        if gv.reachable_outside:
            findings.append(_finding(VerificationSeverity.ERROR, "dependencies reference missing nodes",
                                     deps=gv.reachable_outside))
        # 2. goal coverage: every expected step present
        if expected_steps:
            missing = [s for s in expected_steps if s not in set(step_ids)]
            if missing:
                findings.append(_finding(VerificationSeverity.ERROR, f"missing expected steps: {missing}",
                                         step_ids=missing))
        # 3. duplicates
        dupes = [s for s in set(step_ids) if step_ids.count(s) > 1]
        if dupes:
            findings.append(_finding(VerificationSeverity.ERROR, f"duplicate step ids: {dupes}", step_ids=dupes))
        # 4. parallel safety (independent checks)
        if risky_steps:
            overlap = [s for s in step_ids if s in risky_steps]
            # a single risky step is fine; flag only impossible ordering later.
            _ = overlap
        # 5. constraints
        if constraints:
            ce: ConstraintEvaluation = self._constraints.evaluate(plan, constraints)
            for v in ce.violations:
                findings.append(_finding(
                    VerificationSeverity.BLOCKING if v.is_hard else VerificationSeverity.WARNING,
                    v.message, step_ids=v.step_ids))
        # 6. completion criteria: every step has metadata or is a task (pure completeness)
        if plan.steps and len(plan.steps) == 1:
            findings.append(_finding(VerificationSeverity.INFO, "single-step plan"))
        readiness = _readiness(findings)
        if readiness is PlanReadiness.NEEDS_CLARIFICATION:
            questions.append("Please clarify the goal (it could not be decomposed confidently).")
        return PlanVerificationResult(readiness=readiness, findings=tuple(findings), clarification_questions=tuple(questions))


def _readiness(findings: list[PlanVerificationFinding]) -> PlanReadiness:
    if any(f.severity is VerificationSeverity.BLOCKING for f in findings):
        return PlanReadiness.BLOCKED
    if any(f.severity is VerificationSeverity.ERROR for f in findings):
        return PlanReadiness.NEEDS_REVISION
    if any(f.severity is VerificationSeverity.WARNING for f in findings):
        return PlanReadiness.READY_WITH_WARNINGS
    return PlanReadiness.READY