"""Governance audit events + observer/metrics (PR #186).

Structured, correlation-tagged events drive the audit trail; a light
:class:`GovernanceObserver` counts metrics for PR #187 (Prometheus/OTel
exporters are OUT of scope). Event payloads and metric labels NEVER contain
prompts, credentials or other sensitive content.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

#: Canonical governance event kinds.
REQUEST_AUTHORIZED = "REQUEST_AUTHORIZED"
REQUEST_REJECTED = "REQUEST_REJECTED"
BUDGET_RESERVED = "BUDGET_RESERVED"
BUDGET_RELEASED = "BUDGET_RELEASED"
BUDGET_RECONCILED = "BUDGET_RECONCILED"
QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
USAGE_RECORDED = "USAGE_RECORDED"
COST_ESTIMATED = "COST_ESTIMATED"
COST_RECONCILED = "COST_RECONCILED"
POLICY_CHANGED = "POLICY_CHANGED"
POLICY_VIOLATION = "POLICY_VIOLATION"
ACCOUNTING_FAILURE = "ACCOUNTING_FAILURE"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class GovernanceEvent:
    event_type: str
    request_id: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event_type,
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            **{k: v for k, v in self.payload.items()},
        }


class EventSink:
    """Base event sink (extend to persist / forward)."""

    def emit(self, event: GovernanceEvent) -> None:  # noqa: B027 - default no-op
        ...


class InMemoryEventSink(EventSink):
    def __init__(self) -> None:
        self.events: list[GovernanceEvent] = []

    def emit(self, event: GovernanceEvent) -> None:
        self.events.append(event)

    def of_type(self, event_type: str) -> list[GovernanceEvent]:
        return [e for e in self.events if e.event_type == event_type]


class CallbackEventSink(EventSink):
    def __init__(self, callback: Callable[[GovernanceEvent], None]) -> None:
        self._cb = callback

    def emit(self, event: GovernanceEvent) -> None:
        self._cb(event)


class GovernanceObserver:
    """Counter interface for PR #187; never throws on observer failure."""

    def track(self, metric: str, amount: float | int = 1) -> None:
        """Record a metric delta. Override in a metrics backend."""

    def gauge(self, metric: str, value: float | int) -> None:
        """Set an absolute gauge value (e.g. budget utilization)."""


class InMemoryMetricsObserver(GovernanceObserver):
    def __init__(self) -> None:
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}

    def track(self, metric: str, amount: float | int = 1) -> None:
        self._counters[metric] = self._counters.get(metric, 0.0) + amount

    def gauge(self, metric: str, value: float | int) -> None:
        self._gauges[metric] = value

    def get(self, metric: str) -> float:
        return self._counters.get(metric, 0.0)

    def gauge_value(self, metric: str) -> float | None:
        return self._gauges.get(metric)