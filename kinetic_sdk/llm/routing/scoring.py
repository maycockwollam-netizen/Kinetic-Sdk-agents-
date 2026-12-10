"""Candidate scoring (PR #185).

Scoring is strictly SEPARATED from filtering (only qualified candidates reach
here). Rules on data honesty:

* **Missing data is excluded, never treated as favourable** — unknown cost is
  not free, unknown latency is not fastest, unknown reliability is not perfect.
* Capability score comes from the structured :func:`match_matrix` (required
  already MATCH by the filter).
* Cost/latency/reliability dimensions are normalised across the survivor SET
  (min -> 1.0, max -> 0 for inverse dimensions), or dropped when absent.
* Tie-breaking is fully deterministic (total desc, then provider, then model).

``estimate_request_cost`` is explicitly an ESTIMATE (never actual usage; not a
billing/governance value — the PR does not do budget enforcement).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from kinetic_sdk.llm.routing.candidates import ModelCandidate
from kinetic_sdk.llm.routing.matching import capability_coverage
from kinetic_sdk.llm.routing.requirements import RouterRequest

#: Minimum samples before reliability history is trusted (avoid judging a
#: model from one single result).
MIN_RELIABILITY_SAMPLES = 3

#: Missing-data minimum samples for a candidate to be considered on a dimension.
EstimateFn = Callable[[ModelCandidate, RouterRequest], float | None]

_DEFAULT_WEIGHTS = {
    "capability": 0.5,
    "context": 0.12,
    "cost": 0.14,
    "latency": 0.12,
    "reliability": 0.12,
}

#: Public copy used by routers to overlay preferences (6.1 operational fields).
DEFAULT_WEIGHTS = dict(_DEFAULT_WEIGHTS)


def preference_weights(
    request: Any = None, base: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Per-request scoring weights derived from latency/cost/reliability prefers.

    Makes the declared ``latency_preference`` / ``cost_preference`` /
    ``reliability_preference`` fields OPERATIONAL: a ``low`` latency preference
    boosts the latency dimension (and so on). ``medium`` / unset keep the base.
    """
    weights = dict(base) if base is not None else dict(DEFAULT_WEIGHTS)

    def scale(key: str, factor: float) -> None:
        weights[key] = max(0.0, weights.get(key, 0.0) * factor)

    if request is None:
        return weights
    if request.latency_preference == "low":
        scale("latency", 3.0)
    elif request.latency_preference == "high":
        scale("latency", 0.3)
    if request.cost_preference == "low":
        scale("cost", 3.0)
    elif request.cost_preference == "high":
        scale("cost", 0.3)
    if request.reliability_preference == "high":
        scale("reliability", 3.0)
    elif request.reliability_preference == "low":
        scale("reliability", 0.3)
    return weights


@dataclass(frozen=True)
class ScoreBreakdown:
    """Explainable per-dimension score for a candidate."""

    capability: float | None = None
    context: float | None = None
    cost: float | None = None
    latency: float | None = None
    reliability: float | None = None
    total: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "context": self.context,
            "cost": self.cost,
            "latency": self.latency,
            "reliability": self.reliability,
            "total": self.total,
            "note": self.note,
        }


def estimate_request_cost(
    candidate: ModelCandidate,
    request: RouterRequest,
    *,
    estimated_input_tokens: int | None = None,
    estimated_output_tokens: int | None = None,
) -> float | None:
    """Estimated cost of one request on *candidate* (or ``None`` = unknown).

    Unknown pricing is ``None`` — never treated as zero. This is an estimate
    for routing only; it has nothing to do with actual usage/billing.
    """
    pricing = candidate.cost
    input_price = pricing.get("input_price") or pricing.get("input_per_1k")
    output_price = pricing.get("output_price") or pricing.get("output_per_1k")
    if input_price is None and output_price is None:
        return None
    est_in = estimated_input_tokens or request.hints.get("estimated_input_tokens") or 1000
    est_out = estimated_output_tokens or request.hints.get("estimated_output_tokens") or 500
    total = 0.0
    if input_price is not None:
        total += float(input_price) / 1000.0 * est_in
    if output_price is not None:
        total += float(output_price) / 1000.0 * est_out
    return total


def latency_ms_of(candidate: ModelCandidate) -> float | None:
    return candidate.health.snapshot.latency_ms if candidate.health.snapshot else None


def reliability_of(candidate: ModelCandidate, *, min_samples: int = MIN_RELIABILITY_SAMPLES) -> float | None:
    snap = candidate.health.snapshot
    if snap is None:
        return None
    total = snap.success_count + snap.failure_count
    if total < min_samples:
        return None
    return snap.success_count / total


def _normalize(value: float, low: float, high: float, *, invert: bool) -> float:
    if high == low:
        return 1.0
    ratio = (value - low) / (high - low)
    return 1.0 - ratio if invert else ratio


def score_candidates(
    candidates: Sequence[ModelCandidate],
    request: RouterRequest,
    *,
    weights: Mapping[str, float] | None = None,
    estimate: EstimateFn = estimate_request_cost,
) -> dict[tuple[str, str], ScoreBreakdown]:
    """Score every survivor with set-level normalisation; deterministic.

    A dimension absent across the whole set is dropped from the weighted
    total; a dimension absent for ONE candidate is excluded for that candidate
    only (and the weights re-normalised). Never reads external metrics.
    """
    w = dict(_DEFAULT_WEIGHTS if weights is None else weights)

    costs: dict[tuple[str, str], float | None] = {c.key: estimate(c, request) for c in candidates}
    latencies: dict[tuple[str, str], float | None] = {
        c.key: latency_ms_of(c) for c in candidates
    }
    rels: dict[tuple[str, str], float | None] = {
        c.key: reliability_of(c) for c in candidates
    }

    def span(values: Sequence[float | None]) -> tuple[float, float] | None:
        present = [v for v in values if v is not None]
        if not present:
            return None
        return (min(present), max(present))

    cost_span = span(list(costs.values()))
    lat_span = span(list(latencies.values()))
    rel_span = span(list(rels.values()))

    breakdowns: dict[tuple[str, str], ScoreBreakdown] = {}
    for c in candidates:
        capability = capability_coverage(request, c.capabilities)
        context = _context_score(c, request)
        cost = None
        cost_val = costs.get(c.key)
        if cost_val is not None and cost_span is not None:
            cost = _normalize(cost_val, cost_span[0], cost_span[1], invert=True)
        latency = None
        lat_val = latencies.get(c.key)
        if lat_val is not None and lat_span is not None:
            latency = _normalize(lat_val, lat_span[0], lat_span[1], invert=True)
        reliability = None
        rel_val = rels.get(c.key)
        if rel_val is not None and rel_span is not None:
            reliability = _normalize(rel_val, rel_span[0], rel_span[1], invert=False)

        dims = {
            "capability": capability,
            "context": context,
            "cost": cost,
            "latency": latency,
            "reliability": reliability,
        }
        present_w = sum(w[name] for name, value in dims.items() if value is not None and name in w)
        total = None
        if present_w > 0:
            total = sum(
                w[name] * value for name, value in dims.items()
                if value is not None and name in w
            ) / present_w

        breakdowns[c.key] = ScoreBreakdown(
            capability=capability, context=context, cost=cost,
            latency=latency, reliability=reliability, total=total,
            note=_coverage_note(c, request, cost, latency, reliability),
        )
    return breakdowns


def _context_score(candidate: ModelCandidate, request: RouterRequest) -> float | None:
    ctx = None
    if candidate.capabilities is not None and candidate.capabilities.context_window:
        ctx = candidate.capabilities.context_window
    if ctx is None:
        return None  # unknown context -> dimension excluded
    if request.min_context_window is None:
        return 1.0
    return min(1.0, ctx / request.min_context_window)


def _coverage_note(candidate: ModelCandidate, request: RouterRequest,
                   cost: float | None, latency: float | None, reliability: float | None) -> str:
    parts = []
    if cost is None:
        parts.append("cost unknown")
    if latency is None:
        parts.append("latency unknown")
    if reliability is None:
        parts.append("reliability unknown")
    return ", ".join(parts) if parts else "all signals present"


def selection_order(score: ScoreBreakdown, provider_id: str, model: str) -> tuple[float, str, str]:
    """Deterministic ordering key: total desc, then provider, then model."""
    return (score.total if score.total is not None else -1.0, provider_id, model)