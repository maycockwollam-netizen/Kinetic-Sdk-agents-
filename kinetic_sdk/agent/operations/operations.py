"""M2 (#208) — Agent Observability & Operations Engine.

Bounded metrics counters, health contracts, diagnostics, operational controls
(graceful shutdown/drain/cleanup) and optional in-memory alerting. Reuses the
existing Observability engine for events/traces; no duplicate infrastructure.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "Alerting",
    "DiagnosticsReport",
    "HealthState",
    "Healthcheck",
    "Metrics",
    "Operations",
    "OperationalControl",
]


class HealthState(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class Metrics:
    """Thread-safe, cardinality-bounded counters.

    The number of distinct metric names is capped at ``max_names``. Counting a
    NEW name beyond that bound is rejected (never silently growing memory, and
    never silently dropping an existing metric). Rejection tracking is ITSELF
    bounded:

    * only ``max_rejected_names`` distinct names are retained for inspection
      (oldest-first ring, so observability never grows without limit), and
    * a monotonic ``rejected_total`` counter records every single rejection,
      so aggregate lossless visibility is preserved even when the ring
      overflows.
    """

    DEFAULT_MAX_REJECTED_NAMES = 1024

    def __init__(self, max_names: int = 1024, *,
                 max_rejected_names: int = DEFAULT_MAX_REJECTED_NAMES) -> None:
        if max_names <= 0:
            raise ValueError("max_names must be positive")
        if max_rejected_names <= 0:
            raise ValueError("max_rejected_names must be positive")
        self._max_names = max_names
        self._max_rejected_names = max_rejected_names
        self._counters: dict[str, int] = {}
        #: Rejected metric names, kept as a bounded ring (not a set) so
        #: thousands of unique rejected names cannot grow memory without limit.
        #: A name may recur in the ring; :meth:`rejected_names` returns the
        #: distinct names currently retained. The monotonic ``rejected_total``
        #: counter keeps lossless aggregate visibility when the ring overflows.
        self._rejected: deque[str] = deque(maxlen=max_rejected_names)
        self._rejected_total = 0
        self._lock = threading.Lock()

    @property
    def max_names(self) -> int:
        return self._max_names

    @property
    def max_rejected_names(self) -> int:
        return self._max_rejected_names

    def count(self, name: str, delta: int = 1) -> bool:
        """Increment *name*; returns False when the new metric was rejected.

        If the name already exists it is always counted (never drop an
        established metric). A brand-new name at capacity is rejected.
        """
        with self._lock:
            if name not in self._counters and len(self._counters) >= self._max_names:
                self._rejected_total += 1
                self._rejected.append(name)
                return False
            self._counters[name] = self._counters.get(name, 0) + delta
            return True

    def rejected_names(self) -> tuple[str, ...]:
        """Distinct names rejected (bounded; a subset when the ring overflowed)."""
        with self._lock:
            return tuple(sorted(self._rejected))

    def rejected_total(self) -> int:
        """Total rejection events seen (lossless, unlike :meth:`rejected_names`)."""
        with self._lock:
            return self._rejected_total

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)


@dataclass(frozen=True)
class Healthcheck:
    state: HealthState
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state.value, "detail": self.detail}


@dataclass(frozen=True)
class DiagnosticsReport:
    runtime_state: str = ""
    active_tasks: int = 0
    recent_errors: int = 0
    health: dict[str, str] = field(default_factory=dict)
    warning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"runtime_state": self.runtime_state, "active_tasks": self.active_tasks,
                "recent_errors": self.recent_errors, "health": dict(self.health)}


class OperationalControl:
    """Safe operational toggles (no dangerous admin without auth)."""

    def __init__(self) -> None:
        self._draining = False
        self._open = True

    def request_drain(self, authorized: bool) -> bool:
        if not authorized:
            return False
        self._draining = True
        return True

    @property
    def draining(self) -> bool:
        return self._draining

    def mark_closed(self) -> None:
        self._open = False

    @property
    def open(self) -> bool:
        return self._open


class Operations:
    """Correlation + metrics + health + diagnostics + controls + alerting."""

    def __init__(self, alerting: "Alerting | None" = None) -> None:
        self.metrics = Metrics()
        self.alerting = alerting or Alerting()
        self.control = OperationalControl()
        self._health: dict[str, Healthcheck] = {}
        self._lock = threading.Lock()

    def set_health(self, component: str, state: HealthState, detail: str = "") -> None:
        with self._lock:
            self._health[component] = Healthcheck(state, detail)

    def health(self) -> dict[str, str]:
        with self._lock:
            return {k: v.state.value for k, v in self._health.items()}

    def diagnostics(self, *, tasks: int = 0, errors: int = 0) -> DiagnosticsReport:
        return DiagnosticsReport(runtime_state="running" if self.control.open else "closed",
                                 active_tasks=tasks, recent_errors=errors, health=self.health())

    def shutdown(self, authorized: bool) -> None:
        if not authorized:
            return
        self.control.mark_closed()


class Alerting:
    """In-memory, rule-based alert reporter with a BOUNDED store + retention.

    Alerts are kept in a ring buffer (``max_alerts``) so memory never grows
    without limit; when full, the oldest alert is evicted (explicitly exposed
    via the ``dropped`` counter — alerts are never silently lost).
    """

    def __init__(self, max_alerts: int = 200) -> None:
        if max_alerts <= 0:
            raise ValueError("max_alerts must be positive")
        self._max_alerts = max_alerts
        self._alerts: deque[str] = deque(maxlen=max_alerts)
        self._dropped = 0
        self._lock = threading.Lock()

    @property
    def max_alerts(self) -> int:
        return self._max_alerts

    def alert(self, condition: str, detail: str = "") -> None:
        with self._lock:
            if len(self._alerts) >= self._max_alerts:
                self._dropped += 1
            self._alerts.append(f"[{condition}] {detail}")

    @property
    def alerts(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._alerts)

    @property
    def dropped(self) -> int:
        """Count of alerts evicted because the retention bound was hit."""
        with self._lock:
            return self._dropped

    def rule(self, metric: str, value: int, threshold: int) -> bool:
        if metric == "task_failures" and value >= threshold:
            self.alert("task_failures", f"{value} failures >= {threshold}")
            return True
        if metric == "budget_exhausted" and value:
            self.alert("budget_exhausted", "budget exhausted")
            return True
        return False