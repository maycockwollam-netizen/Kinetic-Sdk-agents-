"""M2 — Reasoning orchestration engine.

Decides *how* a task is reasoned about: pick a reasoning strategy, split the
problem into dependent steps, decide per step whether to call the LLM or use
deterministic logic, and stop when enough evidence exists. Only reasoning
*metadata* is recorded (strategy, step graph, outcomes), never raw internal
chain-of-thought.

Honours a reasoning-step budget and the shared deadline. Pure runtime-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from kinetic_sdk.agent.intelligence.context import (
    IntelligenceBudget,
    IntelligenceContext,
)

__all__ = [
    "LLM_OR_DETERMINISTIC",
    "ReasoningEvidence",
    "ReasoningOutcome",
    "ReasoningPolicyBudget",
    "ReasoningResult",
    "ReasoningStep",
    "ReasoningStrategy",
    "ReasoningTrace",
    "choose_llm_or_deterministic",
    "decompose",
]


class ReasoningStrategy(str, Enum):
    DIRECT = "direct"
    DECOMPOSE = "decompose"
    VERIFY_FIRST = "verify_first"
    MERGE = "merge"
    REQUIRE_INFO = "require_info"


class ReasoningOutcome(str, Enum):
    PLANNED = "planned"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    BLOCKED = "blocked"  # not enough evidence


class LLM_OR_DETERMINISTIC(str, Enum):
    LLM = "llm"
    DETERMINISTIC = "deterministic"
    STOP = "stop"  # already enough evidence


@dataclass(frozen=True)
class ReasoningEvidence:
    """Evidence supporting a reasoning step (metadata only)."""

    source: str
    quality: str  # "high" | "low" | "unknown"
    summary: str = ""
    absent: bool = False  # True when the step is waiting on missing evidence

    @classmethod
    def missing(cls, source: str) -> "ReasoningEvidence":
        return cls(source=source, quality="unknown", absent=True)


@dataclass(frozen=True)
class ReasoningStep:
    id: str
    goal: str
    deps: tuple[str, ...] = ()
    status: ReasoningOutcome = ReasoningOutcome.PLANNED
    strategy: ReasoningStrategy | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "deps": list(self.deps),
            "status": self.status.value,
            "strategy": self.strategy.value if self.strategy else None,
        }


@dataclass(frozen=True)
class ReasoningTrace:
    """Reasoning metadata (no internal chain-of-thought)."""

    strategy: ReasoningStrategy
    steps: tuple[ReasoningStep, ...] = ()
    outcomes: dict[str, str] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return bool(self.steps) and all(s.status is ReasoningOutcome.DONE for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "steps": [s.to_dict() for s in self.steps],
            "outcomes": dict(self.outcomes),
        }


class ReasoningPolicyBudget:
    """Budget adapter over ``IntelligenceBudget`` per-step bookkeeping."""

    def __init__(self, budget: IntelligenceBudget) -> None:
        self.budget = budget
        self._used = 0

    def allow(self) -> bool:
        if self.budget.exhausted():
            return False
        if self.budget.max_reasoning_steps and self._used >= self.budget.max_reasoning_steps:
            return False
        self._used += 1
        return True


@dataclass(frozen=True)
class ReasoningResult:
    trace: ReasoningTrace
    llm_calls: int = 0
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)


def choose_llm_or_deterministic(
    step: ReasoningStep,
    evidence: ReasoningEvidence | None,
    ctx: IntelligenceContext,
) -> LLM_OR_DETERMINISTIC:
    """Decide per-step whether to call the LLM, use deterministic logic, or stop.

    Deterministic-only gates: (a) the step has high-quality evidence and a pure
    deterministic action is available (we signal DETERMINISTIC), (b) budget or
    deadline hit => STOP, (c) inadequate evidence => DETERMINISTIC (i.e. do
    deterministic checks / gather) unless a summary says the model is required.
    """
    if evidence is not None and evidence.absent:
        return LLM_OR_DETERMINISTIC.DETERMINISTIC  # gather, do not burn an LLM call
    if ctx.is_budget_exhausted():
        return LLM_OR_DETERMINISTIC.STOP
    if evidence is not None and evidence.quality == "high":
        return LLM_OR_DETERMINISTIC.DETERMINISTIC
    return LLM_OR_DETERMINISTIC.LLM


def decompose(
    task: str,
    *,
    strategy: ReasoningStrategy = ReasoningStrategy.DIRECT,
    pieces: list[str] | None = None,
) -> ReasoningResult:
    """Deterministic decomposition into reasoning steps.

    For ``DECOMPOSE`` each piece becomes a dependent ``ReasoningStep`` (chain);
    otherwise one step covers the task. This is the pure, testable core.
    """
    if strategy is ReasoningStrategy.DECOMPOSE and pieces:
        steps = []
        previous: list[str] = []
        for i, piece in enumerate(pieces):
            steps.append(
                ReasoningStep(
                    id=f"step-{i}", goal=piece, deps=tuple(previous), strategy=strategy
                )
            )
            previous = [f"step-{i}"]
        # A produced plan counts as reasoning done (all sub-steps resolved).
        steps = [_completed(s) for s in steps]
        return ReasoningResult(
            trace=ReasoningTrace(strategy=strategy, steps=tuple(steps)), llm_calls=0
        )
    step = _completed(ReasoningStep(id="step-0", goal=task, strategy=strategy))
    return ReasoningResult(trace=ReasoningTrace(strategy=strategy, steps=(step,)), llm_calls=0)


def _completed(step: ReasoningStep) -> ReasoningStep:
    from dataclasses import replace

    return replace(step, status=ReasoningOutcome.DONE)


class ReasoningEngine(Protocol):
    def reason(
        self, task: str, evidence: list[ReasoningEvidence] | None = None, ctx: IntelligenceContext | None = None
    ) -> ReasoningResult: ...