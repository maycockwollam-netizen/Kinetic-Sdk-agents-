"""M6 — Reflection & self-correction engine.

Evaluates outcomes against the goal and produces bounded, policy-friendly
``CorrectionProposal``s. Proposals are ALWAYS advisory — they are applied only
through Agent Core controls. Can never grant permissions, wipe audit history,
change policy, or mark a task complete without evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "CorrectionDecision",
    "CorrectionProposal",
    "CorrectionTarget",
    "ReflectionContext",
    "ReflectionEngine",
    "ReflectionFinding",
    "ReflectionHistory",
    "ReflectionPolicy",
    "ReflectionResult",
    "reflect",
]


class FindingKind(str, Enum):
    FAILED_STEP = "failed_step"
    UNEXPECTED_RESULT = "unexpected_result"
    VERIFICATION_FAILED = "verification_failed"
    TIMEOUT = "timeout"
    CONTRADICTION = "contradiction"
    UNCERTAINTY_HIGH = "uncertainty_high"
    STRATEGY_INEFFECTIVE = "strategy_ineffective"
    COMPLETION_REVIEW = "completion_review"


class CorrectionTarget(str, Enum):
    REPLAN = "replan"
    CHANGE_STRATEGY = "change_strategy"
    ADD_VERIFICATION = "add_verification"
    GATHER_MORE_CONTEXT = "gather_more_context"
    RETRY_STEP = "retry_step"
    REQUEST_APPROVAL = "request_approval"
    REQUEST_USER_CLARIFICATION = "request_user_clarification"
    STOP = "stop"


@dataclass(frozen=True)
class ReflectionContext:
    task: str
    goal_summary: str = ""
    failure_reason: str | None = None
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReflectionFinding:
    kind: FindingKind
    description: str
    severity: str = "medium"  # low | medium | high

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "description": self.description, "severity": self.severity}


@dataclass(frozen=True)
class CorrectionProposal:
    target: CorrectionTarget
    description: str
    evidence: tuple[str, ...] = ()
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.value,
            "description": self.description,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class ReflectionResult:
    findings: tuple[ReflectionFinding, ...]
    proposals: tuple[CorrectionProposal, ...] = ()

    @property
    def has_action(self) -> bool:
        return bool(self.proposals)


@dataclass(frozen=True)
class CorrectionDecision:
    accepted: bool
    notes: str = ""


class ReflectionPolicy:
    """Bounds on reflection so an agent can never loop forever self-correcting."""

    def __init__(self, max_corrections: int = 3, max_replans: int = 3) -> None:
        if max_corrections < 0 or max_replans < 0:
            raise ValueError("budgets must be non-negative")
        self.max_corrections = max_corrections
        self.max_replans = max_replans


class ReflectionHistory:
    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []

    def record(self, finding: ReflectionFinding, proposal: CorrectionProposal | None,
               decision: CorrectionDecision | None = None) -> None:
        self._entries.append({
            "finding": finding.to_dict(),
            "proposal": proposal.to_dict() if proposal else None,
            "decision": None if decision is None else {"accepted": decision.accepted, "notes": decision.notes},
        })

    @property
    def entries(self) -> list[dict[str, Any]]:
        return list(self._entries)

    def repeated(self, proposal_key: str, within: int = 3) -> bool:
        """Cycle detection: the same corrective proposal seen recently."""
        recent = self._entries[-within:]
        return sum(1 for e in recent if (e.get("proposal") or {}).get("description") == proposal_key) >= 2


class ReflectionEngine:
    """Deterministic mapping of failure signals to corrective proposals."""

    def __init__(self, policy: ReflectionPolicy | None = None) -> None:
        self.policy = policy or ReflectionPolicy()

    def reflect(
        self, ctx: ReflectionContext, history: ReflectionHistory | None = None,
        *, signals: list[FindingKind] | None = None,
    ) -> ReflectionResult:
        found: list[ReflectionFinding] = []
        proposals: list[CorrectionProposal] = []
        history = history or ReflectionHistory()

        if signals and FindingKind.FAILED_STEP in signals:
            found.append(ReflectionFinding(FindingKind.FAILED_STEP,
                                           ctx.failure_reason or "a task step failed", "medium"))
            proposals.append(CorrectionProposal(
                CorrectionTarget.RETRY_STEP, "retry the failed step once with corrected inputs",
                ctx.evidence, "retry-1"))
        if signals and FindingKind.VERIFICATION_FAILED in signals:
            found.append(ReflectionFinding(FindingKind.VERIFICATION_FAILED,
                                           "verification did not pass", "high"))
            proposals.append(CorrectionProposal(
                CorrectionTarget.ADD_VERIFICATION, "strengthen verification evidence before completing",
                ctx.evidence, "verify-1"))
        if signals and FindingKind.STRATEGY_INEFFECTIVE in signals:
            found.append(ReflectionFinding(FindingKind.STRATEGY_INEFFECTIVE,
                                           "current strategy is not producing progress", "high"))
            proposals.append(CorrectionProposal(
                CorrectionTarget.CHANGE_STRATEGY, "switch to a different strategy",
                ctx.evidence, "strategy-1"))
        if signals and FindingKind.UNCERTAINTY_HIGH in signals:
            found.append(ReflectionFinding(FindingKind.UNCERTAINTY_HIGH,
                                           "uncertainty exceeds policy threshold", "high"))
            proposals.append(CorrectionProposal(
                CorrectionTarget.GATHER_MORE_CONTEXT, "gather more evidence / ask the user",
                ctx.evidence, "context-1"))
        if signals and FindingKind.TIMEOUT in signals:
            found.append(ReflectionFinding(FindingKind.TIMEOUT, "task timed out", "high"))
            proposals.append(CorrectionProposal(
                CorrectionTarget.STOP, "stop on timeout; preserve partial checkpoint", ctx.evidence, "stop-1"))

        # Deduplicate identical proposals via history cycle detection.
        final: list[CorrectionProposal] = []
        for p in proposals:
            if history.repeated(p.description):
                continue
            final.append(p)
        # Budget: cap the number of actionable corrections.
        return ReflectionResult(
            findings=tuple(found),
            proposals=tuple(final[: max(self.policy.max_corrections, 0) if self.policy.max_corrections else len(final)]),
        )


def reflect(ctx: ReflectionContext, history: ReflectionHistory | None = None,
            *, signals: list[FindingKind] | None = None) -> ReflectionResult:
    return ReflectionEngine().reflect(ctx, history, signals=signals)