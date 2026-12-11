"""M5 (#206) — Multi-Agent Evaluation Engine.

Deterministic metrics for collaboration quality/communication/delegation, plus
a single-vs-multi comparative report. Distinguishes measured / estimated /
unavailable; never invents numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["EvalDimensions", "MetricsReport", "MultiAgentEvaluator", "compare_vs_baseline"]


@dataclass(frozen=True)
class MetricsReport:
    task_success_rate: float | None = None
    collaboration_completion_rate: float | None = None
    delegation_success_rate: float | None = None
    message_delivery_failure_rate: float | None = None
    duplicate_message_rate: float | None = None
    retry_rate: float | None = None
    worker_availability: float | None = None
    coordination_overhead: float | None = None
    cost_per_completed_task: float | None = None
    latency_per_completed_task: float | None = None
    measured: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {k: ("NOT_MEASURED" if getattr(self, k) is None else round(getattr(self, k), 4))
                for k in ["task_success_rate", "collaboration_completion_rate", "delegation_success_rate",
                          "message_delivery_failure_rate", "duplicate_message_rate", "retry_rate",
                          "worker_availability", "coordination_overhead", "cost_per_completed_task",
                          "latency_per_completed_task"]}


class MultiAgentEvaluator:
    """Computes deterministic metrics from recorded outcomes."""

    def evaluate(
        self,
        *,
        tasks_completed: int, tasks_total: int,
        collabs_completed: int, collabs_total: int,
        delegations_succeeded: int, delegations_total: int,
        messages_delivered: int, messages_total: int,
        duplicates: int,
        retries: int,
        workers_ready: int, workers_total: int,
        cost: float | None = None,
        latency: float | None = None,
    ) -> MetricsReport:
        measured: set[str] = set()
        t_success = _rate(tasks_completed, tasks_total, measured, "task_success_rate")
        c_complete = _rate(collabs_completed, collabs_total, measured, "collaboration_completion_rate")
        d_success = _rate(delegations_succeeded, delegations_total, measured, "delegation_success_rate")
        m_fail = None if messages_total == 0 else 1.0 - messages_delivered / messages_total
        dup_rate = None if messages_total == 0 else duplicates / messages_total
        r_rate = None if tasks_total == 0 else retries / tasks_total
        w_av = None if workers_total == 0 else workers_ready / workers_total
        if m_fail is not None:
            measured.add("message_delivery_failure_rate")
        if dup_rate is not None:
            measured.add("duplicate_message_rate")
        if r_rate is not None:
            measured.add("retry_rate")
        if w_av is not None:
            measured.add("worker_availability")
        if cost is not None:
            measured.add("cost_per_completed_task")
        if latency is not None:
            measured.add("latency_per_completed_task")
        return MetricsReport(task_success_rate=t_success, collaboration_completion_rate=c_complete,
                             delegation_success_rate=d_success, message_delivery_failure_rate=m_fail,
                             duplicate_message_rate=dup_rate, retry_rate=r_rate,
                             worker_availability=w_av, coordination_overhead=_estimate_overhead(),
                             cost_per_completed_task=_cost_per(cost, tasks_completed),
                             latency_per_completed_task=_cost_per(latency, tasks_completed),
                             measured=measured)


def compare_vs_baseline(single: MetricsReport, multi: MetricsReport) -> dict[str, str]:
    """Honest, direction-aware comparison; multi is NOT assumed superior."""
    out: dict[str, str] = {}
    higher_better = {"task_success_rate", "collaboration_completion_rate", "delegation_success_rate"}
    for name in ["task_success_rate", "collaboration_completion_rate", "delegation_success_rate",
                 "coordination_overhead", "cost_per_completed_task", "latency_per_completed_task"]:
        s, m = getattr(single, name), getattr(multi, name)
        if s is None or m is None:
            out[name] = "NOT_MEASURED"
        elif s == m:
            out[name] = "equal"
        elif name in higher_better:
            out[name] = "multi_better" if m > s else "multi_worse"
        else:
            out[name] = "multi_better" if m < s else "multi_worse"
    return out


def _rate(part: int, total: int, measured: set[str], name: str) -> float | None:
    if total == 0:
        return None
    measured.add(name)
    return part / total


def _cost_per(total_cost: float | None, completed: int) -> float | None:
    if total_cost is None or completed == 0:
        return None
    return total_cost / completed


def _estimate_overhead() -> float | None:
    return None  # unavailable without live timing


# convenience alias for tests
class EvalDimensions:
    DIMENSIONS = ("collaboration", "task_completion", "delegation", "communication",
                  "coordination", "recovery", "resources", "cost", "latency")