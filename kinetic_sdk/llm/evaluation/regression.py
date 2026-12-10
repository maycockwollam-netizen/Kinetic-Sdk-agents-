"""Regression detection (PR #187).

Compares a current run against a BASELINE; never changes routing. Handles:

* missing baseline / missing metric (reported, never treated as zero);
* dataset / evaluator VERSION mismatch (warning; not evaluated unless allowed);
* a regression is only flagged when the delta exceeds a configured THRESHOLD
  (so measurement noise below the threshold is not "regression");
* severity per metric is configurable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from kinetic_sdk.llm.evaluation.baselines import Baseline
from kinetic_sdk.llm.evaluation.reports import EvaluationReport


class RegressionStatus(str, Enum):
    PASS = "PASS"
    REGRESSED = "REGRESSED"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True)
class MetricDelta:
    metric: str
    baseline: float | None
    current: float | None
    delta: float | None
    threshold: float
    severity: str
    direction: str  # "higher_is_worse" | "lower_is_worse"
    status: str  # PASS | REGRESSED | MISSING


@dataclass
class RegressionReport:
    status: RegressionStatus
    baseline_name: str
    deltas: list[MetricDelta] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def regressed(self) -> list[MetricDelta]:
        return [d for d in self.deltas if d.status == "REGRESSED"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "baseline": self.baseline_name,
            "deltas": [{
                "metric": d.metric, "baseline": d.baseline, "current": d.current,
                "delta": d.delta, "threshold": d.threshold, "severity": d.severity,
                "direction": d.direction, "status": d.status,
            } for d in self.deltas],
            "warnings": self.warnings,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        lines = ["## Regression Report", f"- Baseline: {self.baseline_name}", f"- Status: {self.status.value}"]
        if self.warnings:
            lines.append("- Warnings: " + "; ".join(self.warnings))
        lines.append("- Deltas:")
        for d in self.deltas:
            lines.append(f"  - {d.metric}: base={d.baseline} cur={d.current} Δ={d.delta} "
                         f"(threshold {d.threshold}, {d.status})")
        return "\n".join(lines)


def compare(
    baseline: Baseline,
    current: EvaluationReport,
    *,
    thresholds: Mapping[str, float] | None = None,
    severities: Mapping[str, str] | None = None,
    allow_version_mismatch: bool = False,
) -> RegressionReport:
    """Compare *current* against *baseline*; deterministic thresholds config."""
    report = RegressionReport(status=RegressionStatus.PASS, baseline_name=baseline.name)
    thresholds = thresholds or {}
    severities = severities or {}

    if baseline.dataset_version != current.dataset_version:
        report.warnings.append(
            f"dataset version mismatch: baseline v{baseline.dataset_version} vs current "
            f"v{current.dataset_version}")
        if not allow_version_mismatch:
            report.status = RegressionStatus.NOT_EVALUATED
            return report
    ev_versions = baseline.evaluator_versions
    for eid, v in current.evaluator_versions.items():
        if ev_versions.get(eid) not in (None, str(v)):
            report.warnings.append(f"evaluator {eid} version drifted: baseline {ev_versions.get(eid)} vs {v}")
            if not allow_version_mismatch:
                report.status = RegressionStatus.NOT_EVALUATED
                return report

    base_metrics = baseline.metrics
    candidates: dict[str, tuple[float | None, float | None, str]] = {}
    candidates["pass_rate"] = (_num(base_metrics.get("pass_rate")), _num(current.pass_rate), "lower_is_worse")
    candidates["overall_score"] = (_num(base_metrics.get("overall_score")), _num(current.overall_score), "lower_is_worse")
    for eid, stats in current.per_evaluator.items():
        base_stats = (base_metrics.get("per_evaluator") or {}).get(eid) or {}
        candidates[f"eval.{eid}.rate"] = (_num(base_stats.get("rate")), _num(stats.get("rate")), "lower_is_worse")
    base_lat = (base_metrics.get("latency") or {})
    cur_lat = current.latency_summary
    candidates["latency.mean_ms"] = (_num(base_lat.get("mean_ms")), _num(cur_lat.get("mean_ms")), "higher_is_worse")
    base_cost = (base_metrics.get("cost") or {})
    candidates["cost.total"] = (_num(base_cost.get("total")), _num(current.cost_summary.get("total")), "higher_is_worse")

    for metric, (b, c, direction) in candidates.items():
        threshold = thresholds.get(metric, 0.0)
        severity = severities.get(metric, "warning")
        if b is None or c is None:
            report.deltas.append(MetricDelta(metric, b, c, None, threshold, severity, direction, "MISSING"))
            continue
        delta = c - b
        regressed = (delta < -threshold) if direction == "lower_is_worse" else (delta > threshold)
        status = "REGRESSED" if regressed else "PASS"
        report.deltas.append(MetricDelta(metric, b, c, delta, threshold, severity, direction, status))
        if regressed:
            report.status = RegressionStatus.REGRESSED

    comparable = [d for d in report.deltas if d.status in ("PASS", "REGRESSED")]
    if not comparable and report.status is RegressionStatus.PASS:
        # No comparison actually happened (all metrics MISSING) -> never PASS.
        report.status = RegressionStatus.NOT_EVALUATED
        report.warnings.append("no comparable metrics between baseline and current; not evaluated")
    return report


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None