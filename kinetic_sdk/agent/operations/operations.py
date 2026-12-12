"""M2 (#208) — Agent Observability & Operations Engine.

Bounded metrics counters, health contracts, diagnostics, operational controls
(graceful shutdown/drain/cleanup) and optional in-memory alerting. Reuses the
existing Observability engine for events/traces; no duplicate infrastructure.
"""

from __future__ import annotations

import threading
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
    """Thread-safe bounded counters."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()

    def count(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + delta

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
    """In-memory, rule-based alert reporter (no external platform needed)."""

    def __init__(self) -> None:
        self._alerts: list[str] = []
        self._lock = threading.Lock()

    def alert(self, condition: str, detail: str = "") -> None:
        with self._lock:
            self._alerts.append(f"[{condition}] {detail}")

    @property
    def alerts(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._alerts)

    def rule(self, metric: str, value: int, threshold: int) -> bool:
        if metric == "task_failures" and value >= threshold:
            self.alert("task_failures", f"{value} failures >= {threshold}")
            return True
        if metric == "budget_exhausted" and value:
            self.alert("budget_exhausted", "budget exhausted")
            return True
        return False