"""#199 — Predictive Decision Intelligence (deterministic + transparent)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Candidate", "DecisionSupport", "PredictiveDecision", "Predictor"]


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str = ""
    estimate: dict[str, float] = field(default_factory=dict)  # cost/latency/failure


@dataclass(frozen=True)
class Predictor:
    estimates: dict[str, dict[str, float]]

    def predict(self, candidate_id: str) -> dict[str, float]:
        return dict(self.estimates.get(candidate_id, {}))


@dataclass(frozen=True)
class DecisionSupport:
    chosen: str
    score: float
    rationale: str
    evidence: tuple[str, ...] = ()
    confidence: str = "deterministic"
    rejected: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"chosen": self.chosen, "score": self.score, "rationale": self.rationale,
                "confidence": self.confidence, "rejected": list(self.rejected)}


class PredictiveDecision:
    """Ranks candidates by weighted expected cost/latency/failure; deterministic."""

    def __init__(self, *, cost_weight: float = 0.3, latency_weight: float = 0.2,
                 failure_weight: float = 0.5) -> None:
        self.cost_w = cost_weight
        self.lat_w = latency_weight
        self.fail_w = failure_weight

    def decide(self, candidates: list[Candidate], predictor: Predictor | None = None) -> DecisionSupport:
        if not candidates:
            raise ValueError("no candidates")
        scored: list[tuple[float, Candidate]] = []
        for c in candidates:
            est = predictor.predict(c.id) if predictor else c.estimate
            if not est:  # NOT_ENOUGH_DATA -> deterministic conservative estimate
                est = {"cost": 0.5, "latency": 0.5, "failure": 0.5}
            score = (self.cost_w * est.get("cost", 0.5) +
                     self.lat_w * est.get("latency", 0.5) +
                     self.fail_w * est.get("failure", 0.5))
            scored.append((score, c))
        scored.sort(key=lambda s: (s[0], s[1].id))
        best_score, best = scored[0]
        rejected = tuple((c.id, f"score {s:.3f}") for s, c in scored[1:])
        return DecisionSupport(chosen=best.id, score=round(best_score, 3),
                               rationale="min weighted expected cost/latency/failure",
                               evidence=(f"est {best.estimate or 'N/A'}",), rejected=rejected)