"""M4 — Dynamic strategy selection engine.

Chooses an execution strategy (decomposition level, default tool, model hint)
from candidates, tracks transitions with anti-oscillation / anti-repeat guards,
and reports adaptation history. Never expands the task scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from kinetic_sdk.agent.intelligence.context import IntelligenceContext

__all__ = [
    "ExecutionStrategy",
    "StrategyCandidate",
    "StrategyEvaluation",
    "StrategyHistory",
    "StrategySafety",
    "StrategySelection",
    "StrategySelector",
    "StrategyTransition",
    "select_strategy",
]


class DecompositionLevel(str, Enum):
    NONE = "none"          # single effort
    LOW = "low"            # a few coarse steps
    MEDIUM = "medium"      # ordered subgoals
    HIGH = "high"          # fine-grained dependent steps


@dataclass(frozen=True)
class ExecutionStrategy:
    id: str
    name: str = ""
    decomposition_level: DecompositionLevel = DecompositionLevel.MEDIUM
    default_tool: str | None = None
    model_hint: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            object.__setattr__(self, "name", self.id)


@dataclass(frozen=True)
class StrategyCandidate:
    strategy: ExecutionStrategy
    score: float = 0.0
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class StrategySelection:
    selected: StrategyCandidate
    alternatives: tuple[StrategyCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.selected.strategy.id,
            "score": self.selected.score,
            "reasons": list(self.selected.reasons),
            "alternatives": [a.strategy.id for a in self.alternatives],
        }


class StrategyTransition(str, Enum):
    STAY = "stay"
    ADAPT = "adapt"
    REVERT = "revert"


@dataclass(frozen=True)
class StrategyEvaluation:
    """Evaluation of the current strategy against observed execution results."""

    successful: bool
    repeated_failure: bool
    reason: str = ""


class StrategyHistory:
    """Append-only, bounded history of chosen strategies + evaluations."""

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max_entries
        self._entries: list[dict[str, Any]] = []

    def record(self, strategy_id: str, evaluation: StrategyEvaluation | None = None,
               transition: str = StrategyTransition.STAY.value) -> None:
        self._entries.append(
            {"strategy": strategy_id, "transition": transition,
             "evaluation": None if evaluation is None else {
                 "successful": evaluation.successful,
                 "repeated_failure": evaluation.repeated_failure,
                 "reason": evaluation.reason}}
        )
        if len(self._entries) > self.max_entries:
            del self._entries[: len(self._entries) - self.max_entries]

    @property
    def entries(self) -> list[dict[str, Any]]:
        return list(self._entries)

    @property
    def current_strategy(self) -> str | None:
        return self._entries[-1]["strategy"] if self._entries else None

    @property
    def last_evaluation(self) -> StrategyEvaluation | None:
        if not self._entries:
            return None
        e = self._entries[-1].get("evaluation")
        if e is None:
            return None
        return StrategyEvaluation(e["successful"], e["repeated_failure"], e["reason"])


class StrategySafety:
    """Bounds on strategy adaptation (Part VI.4)."""

    def __init__(self, max_transitions: int = 3) -> None:
        self.max_transitions = max_transitions

    def allow_switch(self, history: StrategyHistory, next_strategy: str) -> tuple[bool, str]:
        current = history.current_strategy
        if current is not None and current == next_strategy:
            return False, "avoid re-selecting the current strategy (oscillation guard)"
        failures = [e for e in history.entries if (e.get("evaluation") or {}).get("repeated_failure")]
        if len(failures) >= self.max_transitions:
            return False, f"strategy-transition budget exhausted ({len(failures)})"
        seen = [e["strategy"] for e in history.entries]
        if len(seen) >= 2 and seen[-1] != seen[-2] and seen[-2] == next_strategy:
            # we just abandoned next_strategy one step ago -> A->B->A oscillation.
            return False, "oscillation detected (A->B->A)"
        return True, ""


class StrategySelector:
    """Deterministic selection baseline: pick by candidate score, honour safety."""

    def __init__(self, safety: StrategySafety | None = None) -> None:
        self.safety = safety or StrategySafety()

    def select(
        self,
        candidates: list[StrategyCandidate],
        history: StrategyHistory,
        ctx: IntelligenceContext | None = None,
    ) -> tuple[StrategySelection, bool]:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        ranked = sorted(candidates, key=lambda c: c.score, reverse=True)
        best = ranked[0]
        allowed, reason = True, ""
        if history.current_strategy is not None:
            allowed, reason = self.safety.allow_switch(history, best.strategy.id)
        if not allowed:
            # Cannot switch: keep the current strategy and report the refusal.
            current = history.current_strategy
            stay = next((c for c in candidates if c.strategy.id == current), None)
            if stay is not None:
                return StrategySelection(selected=stay, alternatives=tuple(ranked)), False
            return StrategySelection(selected=best, alternatives=tuple(ranked)), False
        return StrategySelection(selected=best, alternatives=tuple(ranked)), True


def _default_candidates(task: str) -> list[StrategyCandidate]:
    words = len([w for w in task.split() if w.strip()])
    if words < 12:
        return [StrategyCandidate(ExecutionStrategy("direct", decomposition_level=DecompositionLevel.NONE), 0.9)]
    return [
        StrategyCandidate(ExecutionStrategy("decompose", decomposition_level=DecompositionLevel.HIGH), 0.8),
        StrategyCandidate(ExecutionStrategy("iterate", decomposition_level=DecompositionLevel.MEDIUM), 0.6),
    ]


def select_strategy(
    task: str,
    history: StrategyHistory,
    ctx: IntelligenceContext | None = None,
) -> tuple[StrategySelection, bool]:
    return StrategySelector().select(_default_candidates(task), history, ctx)