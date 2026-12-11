"""M3 — Execution verification engine (independent, false-completion-proof).

Tool success ≠ task success. The verifier evaluates the task against explicit
criteria and evidence, producing VERIFIED / FAILED / INCONCLUSIVE / BLOCKED. It
never transitions the Task Lifecycle itself — it only reports readiness so the
CompletionPolicy decision is evidence-driven.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from kinetic_sdk.verify import VerificationEvidence

__all__ = [
    "EvidenceCollection",
    "ExecVerificationState",
    "VerificationCriterion",
    "VerificationEngine",
    "VerificationReport",
    "VerifierFn",
]

VerifierFn = Callable[[dict[str, Any]], "ExecVerificationState | str"]


class ExecVerificationState(str, Enum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class VerificationCriterion:
    id: str
    description: str
    kind: str = "explicit"  # explicit | step | schema | artifact | test | tool | policy
    check: VerifierFn | None = None
    required: bool = True


@dataclass(frozen=True)
class EvidenceCollection:
    """One piece of verification evidence (redacted, safe)."""

    source: str
    reference: str = ""
    criterion: str = ""
    method: str = ""
    result: str = ""
    explanation: str = ""


@dataclass(frozen=True)
class VerificationReport:
    state: ExecVerificationState
    report: tuple[EvidenceCollection, ...] = ()
    reasons: tuple[str, ...] = ()
    criteria_passed: int = 0
    criteria_total: int = 0

    @property
    def verified(self) -> bool:
        return self.state is ExecVerificationState.VERIFIED

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state.value, "reasons": list(self.reasons),
                "criteria_passed": self.criteria_passed, "criteria_total": self.criteria_total}


def _schema_validator(schema: dict[str, Any]) -> VerifierFn:
    def _check(value: dict[str, Any]) -> str:
        if not isinstance(value, dict):
            return ExecVerificationState.FAILED.value
        for prop in schema.get("required", []):
            if prop not in value:
                return ExecVerificationState.FAILED.value
        return ExecVerificationState.VERIFIED.value

    return _check


def _artifact_validator(paths: list[str]) -> VerifierFn:
    def _check(value: dict[str, Any]) -> str:
        missing = [p for p in paths if not value.get(p)]
        return ExecVerificationState.FAILED.value if missing else ExecVerificationState.VERIFIED.value

    return _check


class VerificationEngine:
    """Deterministic verification against explicit criteria."""

    def verify(
        self,
        criteria: list[VerificationCriterion],
        payload: dict[str, Any],
        *,
        required: bool = True,
    ) -> VerificationReport:
        if not criteria:
            state = ExecVerificationState.VERIFIED if not required else ExecVerificationState.NOT_REQUIRED
            return VerificationReport(state=state)
        evidence: list[EvidenceCollection] = []
        passed = 0
        for c in criteria:
            if c.check is None:
                continue  # satisfied structurally when present
            try:
                outcome = c.check(payload)
            except Exception:
                outcome = ExecVerificationState.INCONCLUSIVE.value
            state = ExecVerificationState(outcome if isinstance(outcome, str) else outcome)
            ok = state is ExecVerificationState.VERIFIED
            passed += int(ok)
            evidence.append(EvidenceCollection(
                source=f"validator:{c.kind}", criterion=c.id, method="deterministic",
                result=state.value, explanation=c.description,
            ))
        total = len(criteria)
        if any(e.result == ExecVerificationState.INCONCLUSIVE.value for e in evidence):
            state = ExecVerificationState.INCONCLUSIVE
        elif passed == total:
            state = ExecVerificationState.VERIFIED
        elif all(e.result == ExecVerificationState.FAILED.value for e in evidence):
            state = ExecVerificationState.FAILED
        else:
            state = ExecVerificationState.FAILED
        reasons = tuple(e.explanation for e in evidence if e.result != ExecVerificationState.VERIFIED.value)
        return VerificationReport(state=state, report=tuple(evidence),
                                  reasons=reasons, criteria_passed=passed, criteria_total=total)

    @classmethod
    def from_evidence(
        cls, evidence: VerificationEvidence | None, edition: list[str] | None = None
    ) -> VerificationReport:
        """Baseline evidence check: files touched, commands run, a passing test."""
        if evidence is None:
            return VerificationReport(ExecVerificationState.INCONCLUSIVE, reasons=("no evidence",))
        if evidence.is_verified():
            return VerificationReport(ExecVerificationState.VERIFIED)
        return VerificationReport(ExecVerificationState.FAILED,
                                  reasons=tuple(cls._evidence_gaps(evidence)))

    @staticmethod
    def _evidence_gaps(evidence: VerificationEvidence) -> list[str]:
        gaps = []
        if not evidence.changed_files:
            gaps.append("no changed files")
        if not evidence.commands_run:
            gaps.append("no commands run")
        if not any(str(v).lower() in {"passed", "pass", "ok", "success", "green"} for v in evidence.test_results.values()):
            gaps.append("no successful test result")
        return gaps


def schema_criteria(output_schema: dict[str, Any]) -> list[VerificationCriterion]:
    return [VerificationCriterion("schema", "output matches schema", kind="schema",
                                  check=_schema_validator(output_schema))]


def artifact_criteria(paths: list[str]) -> list[VerificationCriterion]:
    return [VerificationCriterion("artifacts", f"artifacts exist: {paths}", kind="artifact",
                                  check=_artifact_validator(paths))]