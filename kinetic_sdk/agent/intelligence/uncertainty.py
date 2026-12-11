"""M5 — Uncertainty handling engine.

Identifies and assesses uncertainty from real signals and decides how to
resolve it. Confidence is always tagged with a SOURCE and never treated as a
calibrated probability unless it is evidence/execution derived. Resolution is a
proposal that the Agent Core actually carries out (tool call, user message,
strategy switch, pause, refuse).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from kinetic_sdk.agent.intelligence.goal import GoalUnderstandingResult

__all__ = [
    "ConfidenceAssessment",
    "ConfidenceSource",
    "Contradiction",
    "ResolutionAction",
    "UncertaintyAssessment",
    "UncertaintyCategory",
    "UncertaintyResolver",
    "UncertaintySignal",
    "assess",
    "resolve_action",
]


class UncertaintyCategory(str, Enum):
    MISSING_INFORMATION = "missing_information"
    AMBIGUOUS_REQUIREMENTS = "ambiguous_requirements"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    LOW_QUALITY_EVIDENCE = "low_quality_evidence"
    UNKNOWN_TOOL_BEHAVIOR = "unknown_tool_behavior"
    UNCERTAIN_EXECUTION_OUTCOME = "uncertain_execution_outcome"
    MODEL_DISAGREEMENT = "model_disagreement"
    UNVERIFIED_ASSUMPTIONS = "unverified_assumptions"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class ConfidenceSource(str, Enum):
    MODEL_REPORTED = "model_reported"
    EVIDENCE_BASED = "evidence_based"
    EXECUTION_BASED = "execution_based"
    POLICY_BASED = "policy_based"


@dataclass(frozen=True)
class ConfidenceAssessment:
    """A confidence value with an explicit source and calibration flag.

    A ``MODEL_REPORTED`` score is ALWAYS ``calibrated=False`` (the LLM's
    self-declared confidence is not a probability). Evidence/execution-based
    scores may be considered calibrated only when derived from real signals.
    """

    source: ConfidenceSource
    score: float  # [0,1]
    calibrated: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be within [0,1]")
        if self.source is ConfidenceSource.MODEL_REPORTED and self.calibrated:
            raise ValueError("a model-reported score is never calibrated")


@dataclass(frozen=True)
class UncertaintySignal:
    category: UncertaintyCategory
    description: str
    evidence_ids: tuple[str, ...] = ()
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "description": self.description,
            "evidence_ids": list(self.evidence_ids),
            "weight": self.weight,
        }


@dataclass(frozen=True)
class Contradiction:
    id: str
    between: tuple[str, ...]
    statement: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "between": list(self.between), "statement": self.statement}


@dataclass(frozen=True)
class UncertaintyAssessment:
    """All uncertainty signals + the ones still unresolved."""

    signals: tuple[UncertaintySignal, ...] = ()
    resolved: tuple[UncertaintySignal, ...] = ()

    @property
    def unresolved(self) -> tuple[UncertaintySignal, ...]:
        seen = set(self.resolved)
        return tuple(s for s in self.signals if s not in seen)

    @property
    def present(self) -> bool:
        return bool(self.unresolved)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals": [s.to_dict() for s in self.signals],
            "resolved": [s.to_dict() for s in self.resolved],
        }


class ResolutionAction(str, Enum):
    GATHER_MORE_EVIDENCE = "gather_more_evidence"
    VERIFY_WITH_TOOL = "verify_with_tool"
    ASK_USER = "ask_user"
    SWITCH_SAFER_STRATEGY = "switch_safer_strategy"
    PAUSE = "pause"
    REFUSE = "refuse"


def assess(goal_result: GoalUnderstandingResult | None = None,
           contradictions: list[Contradiction] | None = None) -> UncertaintyAssessment:
    """Build an UncertaintyAssessment from real signals (goal problems, contradictions)."""
    signals: list[UncertaintySignal] = []
    if goal_result is not None:
        for p in goal_result.missing:
            signals.append(UncertaintySignal(UncertaintyCategory.MISSING_INFORMATION, p.detail))
        for p in goal_result.ambiguous:
            signals.append(UncertaintySignal(UncertaintyCategory.AMBIGUOUS_REQUIREMENTS, p.detail))
        for p in goal_result.contradictions:
            signals.append(UncertaintySignal(UncertaintyCategory.CONFLICTING_EVIDENCE, p.detail))
        if goal_result.assumptions:
            signals.append(UncertaintySignal(
                UncertaintyCategory.UNVERIFIED_ASSUMPTIONS,
                "goal relies on unverified assumptions",
                tuple(goal_result.assumptions),
            ))
    for c in contradictions or []:
        signals.append(UncertaintySignal(UncertaintyCategory.CONFLICTING_EVIDENCE, c.statement, c.between))
    return UncertaintyAssessment(signals=tuple(signals))


class UncertaintyResolver:
    """Chooses a resolution action from the assessment (deterministic)."""

    SIGNAL_TO_ACTION: dict[UncertaintyCategory, ResolutionAction] = {
        UncertaintyCategory.MISSING_INFORMATION: ResolutionAction.ASK_USER,
        UncertaintyCategory.AMBIGUOUS_REQUIREMENTS: ResolutionAction.ASK_USER,
        UncertaintyCategory.CONFLICTING_EVIDENCE: ResolutionAction.PAUSE,
        UncertaintyCategory.LOW_QUALITY_EVIDENCE: ResolutionAction.GATHER_MORE_EVIDENCE,
        UncertaintyCategory.UNKNOWN_TOOL_BEHAVIOR: ResolutionAction.VERIFY_WITH_TOOL,
        UncertaintyCategory.UNCERTAIN_EXECUTION_OUTCOME: ResolutionAction.VERIFY_WITH_TOOL,
        UncertaintyCategory.MODEL_DISAGREEMENT: ResolutionAction.GATHER_MORE_EVIDENCE,
        UncertaintyCategory.UNVERIFIED_ASSUMPTIONS: ResolutionAction.ASK_USER,
        UncertaintyCategory.INSUFFICIENT_CONTEXT: ResolutionAction.GATHER_MORE_EVIDENCE,
    }

    def resolve(self, assessment: UncertaintyAssessment) -> list[ResolutionAction]:
        return [self.SIGNAL_TO_ACTION[s.category] for s in assessment.unresolved]


def resolve_action(assessment: UncertaintyAssessment) -> list[ResolutionAction]:
    return UncertaintyResolver().resolve(assessment)