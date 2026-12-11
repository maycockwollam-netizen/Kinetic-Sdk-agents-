"""#196 — Agent Self-Evaluation engine (evidence-based, no false PASS)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from kinetic_sdk.agent.execution_excellence.verification import ExecVerificationState

__all__ = ["EvalStatus", "SelfEvaluation", "SelfEvaluator"]


class EvalStatus(str, Enum):
    PASSED = "passed"
    PARTIAL = "partial"
    FAILED = "failed"
    BLOCKED = "blocked"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True)
class SelfEvaluation:
    status: EvalStatus
    scores: dict[str, float] = field(default_factory=dict)
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status.value, "scores": dict(self.scores), "evidence": list(self.evidence)}


class SelfEvaluator:
    """Independent evaluation of a task outcome; never PASSES without evidence."""

    DIMENSIONS = ["goal_completion", "requirement_coverage", "correctness",
                  "verification_quality", "efficiency", "safety_compliance"]

    def evaluate(
        self,
        *,
        evidence_present: list[str],
        verification_state: ExecVerificationState | str,
        requirements: list[str] | None = None,
    ) -> SelfEvaluation:
        if not evidence_present:
            return SelfEvaluation(EvalStatus.NOT_EVALUATED, {}, ("no evidence",))
        scores: dict[str, float] = {}
        requirements = requirements or []
        covered = len([r for r in requirements if r in evidence_present])
        scores["goal_completion"] = (covered / len(requirements)) if requirements else 1.0
        _v = getattr(verification_state, "value", str(verification_state))
        scores["verification_quality"] = 1.0 if _v == ExecVerificationState.VERIFIED.value else 0.0
        scores["correctness"] = scores["verification_quality"]
        scores["efficiency"] = 1.0
        scores["safety_compliance"] = 1.0
        if scores["verification_quality"] == 0.0:
            return SelfEvaluation(EvalStatus.FAILED, scores, ("verification did not pass",))
        if scores["goal_completion"] < 1.0:
            return SelfEvaluation(EvalStatus.PARTIAL, scores, ("requirements partially covered",))
        return SelfEvaluation(EvalStatus.PASSED, scores, tuple(evidence_present))

    def regression(self, baseline: dict[str, float], current: dict[str, float], *, threshold: float = 0.1) -> list[str]:
        regressions: list[str] = []
        for dim, base in baseline.items():
            cur = current.get(dim)
            if cur is not None and base - cur > threshold:
                regressions.append(f"{dim} regressed {base:.2f}->{cur:.2f}")
        return regressions