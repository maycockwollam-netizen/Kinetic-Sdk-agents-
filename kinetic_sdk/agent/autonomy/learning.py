"""#195 — Agent Learning & Optimization engine.

Collects experiences, normalizes them, extracts patterns and emits strategy
*recommendations*. It NEVER changes policy / permissions / model routing / tool
implementations itself; applying a recommendation goes through proper policy and
approval. No online self-modifying code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = ["ExperienceRecord", "LearningEngine", "LearningRecommendation", "LearningSignal"]


class LearningSignal(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    VERIFICATION_FAILED = "verification_failed"
    RETRY_USEFUL = "retry_useful"
    RETRY_WASTED = "retry_wasted"


@dataclass(frozen=True)
class ExperienceRecord:
    task_id: str
    strategy: str
    outcome: str
    tool_calls: int = 0
    retries: int = 0
    cost: float = 0.0
    signal: str = LearningSignal.SUCCESS.value
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "strategy": self.strategy, "outcome": self.outcome,
                "tool_calls": self.tool_calls, "retries": self.retries, "cost": self.cost,
                "signal": self.signal}


@dataclass(frozen=True)
class LearningRecommendation:
    strategy: str
    evidence: tuple[str, ...]
    metric: str = "success_rate"
    strength: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "evidence": list(self.evidence),
                "metric": self.metric, "strength": round(self.strength, 3)}


class LearningEngine:
    """Advisory: collects experiences and recommends strategies with evidence."""

    def __init__(self, max_records: int = 1000, min_samples: int = 2) -> None:
        self.max_records = max_records
        self.min_samples = min_samples
        self._records: list[ExperienceRecord] = []

    def collect(self, record: ExperienceRecord) -> None:
        if not record.task_id or not record.strategy:
            raise ValueError("experience requires task_id and strategy")
        self._records.append(record)
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records:]

    @property
    def records(self) -> tuple[ExperienceRecord, ...]:
        return tuple(self._records)

    def recommend(self) -> list[LearningRecommendation]:
        by_strategy: dict[str, list[ExperienceRecord]] = {}
        for r in self._records:
            by_strategy.setdefault(r.strategy, []).append(r)
        out: list[LearningRecommendation] = []
        for strategy, recs in by_strategy.items():
            if len(recs) < self.min_samples:
                continue
            successes = sum(1 for r in recs if r.signal == LearningSignal.SUCCESS.value)
            rate = successes / len(recs)
            avg_cost = sum(r.cost for r in recs) / len(recs)
            strength = rate * (1.0 / (1.0 + avg_cost))
            out.append(LearningRecommendation(strategy=strategy,
                                              evidence=(f"{len(recs)} samples", f"success {rate:.0%}"),
                                              metric="success_rate", strength=strength))
        out.sort(key=lambda c: -c.strength)
        return out