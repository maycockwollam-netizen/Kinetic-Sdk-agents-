"""Evaluation data models (PR #187)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    """One evaluation case (offline; never stores raw user prompts)."""

    case_id: str
    input: str
    expected: str | None = None
    required_properties: tuple[str, ...] = ()
    tags: frozenset[str] = frozenset()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "input": self.input,
            "expected": self.expected,
            "required_properties": list(self.required_properties),
            "tags": sorted(self.tags),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class EvalInstance:
    """A case paired with the produced response + runtime observables."""

    case: EvalCase
    response: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    latency_ms: float | None = None
    usage: dict[str, Any] | None = None
    cost: dict[str, Any] | None = None  # {actual_cost, estimated_cost, currency, unknown_cost}
    provider: str | None = None
    model: str | None = None
    retries: int = 0
    fallbacks: int = 0
    timeouts: int = 0
    success: bool = True


@dataclass(frozen=True)
class EvalResult:
    """Structured outcome of one evaluator on one instance."""

    evaluator_id: str
    evaluator_version: str
    passed: bool
    score: float  # 0..1
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "passed": self.passed,
            "score": self.score,
            "reason": self.reason,
            "evidence": dict(self.evidence),
        }