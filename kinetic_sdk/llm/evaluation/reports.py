"""Evaluation reports (PR #187): JSON + Markdown, with versions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from kinetic_sdk.llm.evaluation.scorers import weighted_total


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EvaluationReport:
    """Aggregate of one evaluation run (never a single magic number alone)."""

    run_id: str
    dataset_name: str
    dataset_version: int
    evaluator_versions: Mapping[str, str]
    model: str | None = None
    provider: str | None = None
    routing_policy: str | None = None
    sdk_version: str | None = None
    per_evaluator: Mapping[str, Mapping[str, float | int]] = field(default_factory=dict)
    overall_score: float | None = None
    pass_rate: float = 0.0
    passed: int = 0
    total: int = 0
    coverage: float = 0.0  # evaluators with >=1 result / evaluators requested
    latency_summary: Mapping[str, float] = field(default_factory=dict)
    cost_summary: Mapping[str, Any] = field(default_factory=dict)
    reliability_summary: Mapping[str, int] = field(default_factory=dict)
    missing_responses: int = 0
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset": {"name": self.dataset_name, "version": self.dataset_version},
            "evaluator_versions": dict(self.evaluator_versions),
            "identity": {"model": self.model, "provider": self.provider,
                         "routing_policy": self.routing_policy, "sdk_version": self.sdk_version},
            "per_evaluator": {k: dict(v) for k, v in self.per_evaluator.items()},
            "overall_score": self.overall_score,
            "pass_rate": self.pass_rate,
            "passed": self.passed,
            "total": self.total,
            "coverage": self.coverage,
            "latency_summary": dict(self.latency_summary),
            "cost_summary": dict(self.cost_summary),
            "reliability_summary": dict(self.reliability_summary),
            "missing_responses": self.missing_responses,
            "created_at": self.created_at,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        lines = [
            "## Evaluation Run",
            f"- Dataset: {self.dataset_name} (v{self.dataset_version})",
            f"- Model: {self.model or '(none)'}  Provider: {self.provider or '(none)'}  "
            f"Policy: {self.routing_policy or '(none)'}",
            "",
            "### Evaluators",
        ]
        if self.per_evaluator:
            for eid, stats in sorted(self.per_evaluator.items()):
                rate = stats["rate"]
                lines.append(f"- {eid} (v{self.evaluator_versions.get(eid, '?')}): {rate:.2f}")
        else:
            lines.append("- (none ran)")
        lines += [
            "",
            "### Aggregate",
            f"- Pass Rate: {self.pass_rate:.2%} ({self.passed}/{self.total})",
            f"- Overall Score: {self.overall_score:.3f}" if self.overall_score is not None else
            "- Overall Score: (no results)",
            f"- Coverage: {self.coverage:.2f}",
        ]
        if self.latency_summary:
            lines.append(f"- Latency: {self.latency_summary}")
        if self.cost_summary:
            lines.append(f"- Cost: {self.cost_summary}")
        if self.reliability_summary:
            lines.append(f"- Reliability: {self.reliability_summary}")
        return "\n".join(lines)


def build_report(
    *,
    run_id: str,
    dataset_name: str,
    dataset_version: int,
    evaluator_versions: Mapping[str, str],
    results: Sequence[object],
    requested_evaluators: Sequence[str],
    model: str | None = None,
    provider: str | None = None,
    routing_policy: str | None = None,
    sdk_version: str | None = None,
    weights: Mapping[str, float] | None = None,
    latencies: Sequence[float | None] = (),
    actual_costs: Sequence[str | None] = (),
    actual_cost_currencies: Sequence[str | None] = (),
    retries_total: int = 0,
    missing_responses: int = 0,
) -> EvaluationReport:
    from kinetic_sdk.llm.evaluation.models import EvalResult
    from kinetic_sdk.llm.evaluation.scorers import pass_rate as _pr
    from kinetic_sdk.llm.evaluation.scorers import per_evaluator as _pe

    typed = [r for r in results if isinstance(r, EvalResult)]
    per = _pe(typed)
    passed, total, rate = _pr(typed)
    cov = (len(per) / len(requested_evaluators)) if requested_evaluators else 0.0
    present = [v for v in latencies if v is not None]
    lat = {}
    if present:
        lat = {"count": len(present), "mean_ms": sum(present) / len(present),
               "min_ms": min(present), "max_ms": max(present)}
    # Currency-safe cost aggregate: never sum across currencies.
    indexed = list(enumerate(actual_costs))
    costs = [(c, actual_cost_currencies[i] if i < len(actual_cost_currencies) else None)
             for i, c in indexed if c is not None]
    cost_sum = {}
    if costs:
        from decimal import Decimal
        currencies = {cur for _, cur in costs if cur}
        if len(currencies) > 1:
            cost_sum = {"mixed_currency": True, "count": len(costs),
                        "currencies": sorted(currencies)}
        else:
            total_dec = sum((Decimal(c) for c, _ in costs), Decimal(0))
            cost_sum = {"count": len(costs), "total": str(total_dec),
                        "currency": next(iter(currencies), None)}
    rel = {"retries": retries_total}
    return EvaluationReport(
        run_id=run_id,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        evaluator_versions=dict(evaluator_versions),
        model=model, provider=provider, routing_policy=routing_policy, sdk_version=sdk_version,
        per_evaluator=per,
        overall_score=weighted_total(typed, weights),
        pass_rate=rate, passed=passed, total=total, coverage=cov,
        latency_summary=lat, cost_summary=cost_sum, reliability_summary=rel,
        missing_responses=missing_responses,
    )