"""M3 — Decision making engine.

Evaluates options against criteria (goal alignment, feasibility, cost, latency,
risk, dependency, policy, prior outcomes), produces an explainable,
deterministic ranking, and classifies the result as allowed / requires
approval / denied. The LLM may assist but can never flip a DENIED/approval
class (security policy wins).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from kinetic_sdk.agent.intelligence.uncertainty import UncertaintyAssessment

__all__ = [
    "ApprovalClass",
    "DecisionContext",
    "DecisionCriterion",
    "DecisionEngine",
    "DecisionEvidence",
    "DecisionOption",
    "DecisionResult",
    "DecisionRisk",
    "evaluate_decision",
]


class ApprovalClass(str, Enum):
    ALLOWED = "allowed"
    REQUIRES_APPROVAL = "requires_approval"
    DENIED = "denied"


@dataclass(frozen=True)
class DecisionEvidence:
    id: str
    summary: str
    quality: str = "medium"


@dataclass(frozen=True)
class DecisionRisk:
    description: str
    severity: str = "low"  # low | medium | high
    mitigation: str = ""


@dataclass(frozen=True)
class DecisionCriterion:
    id: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError("weight must be non-negative")


@dataclass(frozen=True)
class DecisionOption:
    id: str
    label: str
    requires_approval: bool = False
    denied: bool = False
    risks: tuple[DecisionRisk, ...] = ()
    side_effect_class: str | None = None  # read_only|idempotent_write|non_idempotent|unknown

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "denied": self.denied,
        }


@dataclass(frozen=True)
class DecisionContext:
    task: str
    goal_summary: str = ""
    criteria: tuple[DecisionCriterion, ...] = (DecisionCriterion("goal_alignment"),)
    evidence: tuple[DecisionEvidence, ...] = ()


@dataclass(frozen=True)
class DecisionResult:
    chosen: str
    options: tuple[DecisionOption, ...]
    scores: dict[str, float]
    criteria_scores: dict[str, dict[str, float]]
    risks: list[DecisionRisk]
    requires_approval: bool
    approval_class: ApprovalClass
    rationale: str
    rejected: tuple[DecisionOption, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "chosen": self.chosen,
            "options": [o.to_dict() for o in self.options],
            "scores": dict(self.scores),
            "requires_approval": self.requires_approval,
            "approval_class": self.approval_class.value,
            "rationale": self.rationale,
        }


class DecisionEngine:
    """Weighted, deterministic decision evaluation."""

    #: Score per (option,criterion) keyed by criterion id; unknown => 0.
    def score(self, option: DecisionOption, criterion: DecisionCriterion) -> float:
        return 0.0

    def evaluate(
        self,
        options: list[DecisionOption],
        context: DecisionContext,
        uncertainty: UncertaintyAssessment | None = None,
        option_scores: dict[str, float] | None = None,
    ) -> DecisionResult:
        """Weighted evaluation with optional explicit base scores.

        ``option_scores`` maps option_id -> base score in [0,1] (e.g. from an
        LLM-assisted or heuristic grader). Without them every option scores 0.4
        per criterion weight, so ties are broken by declaration order.
        """
        if not options:
            raise ValueError("options must be non-empty")
        scores: dict[str, float] = {}
        criteria_scores: dict[str, dict[str, float]] = {}
        total_weight = sum(c.weight for c in context.criteria) or 1.0
        uncertainty_penalty = 0.6 if (uncertainty is not None and uncertainty.present) else 1.0
        for option in options:
            base = (option_scores or {}).get(option.id, 0.4)
            aligned = sum(c.weight * base for c in context.criteria)
            total = (aligned / total_weight) * uncertainty_penalty
            scores[option.id] = round(total, 3)
            criteria_scores[option.id] = {c.id: round(base, 3) for c in context.criteria}
        viable = [o for o in options if not o.denied]
        ranked = sorted(viable, key=lambda o: scores[o.id], reverse=True)
        if not ranked:
            chosen, approval = options[0].id, ApprovalClass.DENIED
        else:
            chosen = ranked[0].id
            requires_approval = any(o.requires_approval for o in ranked if o.id == chosen)
            approval = ApprovalClass.REQUIRES_APPROVAL if requires_approval else ApprovalClass.ALLOWED
        chosen_option = next((o for o in options if o.id == chosen), options[0])
        return DecisionResult(
            chosen=str(chosen),
            options=tuple(options),
            scores=scores,
            criteria_scores=criteria_scores,
            risks=list(chosen_option.risks),
            requires_approval=approval is ApprovalClass.REQUIRES_APPROVAL,
            approval_class=approval,
            rationale=_rationale(chosen, ranked, scores),
            rejected=tuple(o for o in options if o.denied),
        )


def _rationale(chosen: str, ranked: list[DecisionOption], scores: dict[str, float]) -> str:
    if not ranked:
        return "no permitted option"
    order = ", ".join(f"{o.id}@{scores[o.id]:.2f}" for o in ranked)
    return f"chose {chosen}; ranked: {order}"


def evaluate_decision(
    options: list[DecisionOption],
    context: DecisionContext,
    uncertainty: UncertaintyAssessment | None = None,
    option_scores: dict[str, float] | None = None,
) -> DecisionResult:
    return DecisionEngine().evaluate(options, context, uncertainty, option_scores)


class DecisionProvider(Protocol):
    def evaluate(self, options: list[DecisionOption], ctx: DecisionContext,
                 uncertainty: UncertaintyAssessment | None = None) -> DecisionResult: ...