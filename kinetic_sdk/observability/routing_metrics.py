"""Routing metrics and a deterministic routing benchmark.

Counters track how often each mode/model is chosen and how often a routed run
succeeds; :func:`evaluate_routing` runs a set of (task, expected-mode) cases
against a router and reports per-mode accuracy — all based on the *decision
objects* the router actually produced (no fake data).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from kinetic_sdk.routing.router import RoutingDecision


class RoutingMetrics:
    """In-memory counters for routing decisions and outcomes."""

    def __init__(self) -> None:
        self._attempts = 0
        self._routes: dict[str, int] = {}
        self._models: dict[str, int] = {}
        self._outcomes: dict[str, int] = {}
        self._costs: list[float] = []
        self._latencies: list[float] = []

    def record(self, decision: RoutingDecision | None, *, success: bool | None = None) -> None:
        self._attempts += 1
        if decision is None:
            self._outcomes["unroutable"] = self._outcomes.get("unroutable", 0) + 1
            return
        mode = decision.mode.value if decision.mode else "?"
        model = decision.model or "?"
        self._routes[mode] = self._routes.get(mode, 0) + 1
        self._models[model] = self._models.get(model, 0) + 1
        if success is not None:
            key = "success" if success else "failure"
            self._outcomes[key] = self._outcomes.get(key, 0) + 1

    def record_cost(self, cost_usd: float) -> None:
        try:
            value = float(cost_usd)
        except (TypeError, ValueError):
            return
        if math.isfinite(value) and value >= 0:
            self._costs.append(value)

    def record_latency(self, seconds: float) -> None:
        try:
            value = float(seconds)
        except (TypeError, ValueError):
            return
        if math.isfinite(value) and value >= 0:
            self._latencies.append(value)

    def snapshot(self) -> dict[str, Any]:
        total = sum(self._routes.values())
        outcomes = dict(self._outcomes)
        return {
            "routing_attempts": self._attempts or total,
            "by_mode": dict(self._routes),
            "by_model": dict(self._models),
            "outcomes": outcomes,
            "avg_cost_usd": round(sum(self._costs) / len(self._costs), 8) if self._costs else None,
            "avg_latency_s": round(sum(self._latencies) / len(self._latencies), 4) if self._latencies else None,
        }

    def success_rate(self) -> float | None:
        ok = self._outcomes.get("success", 0)
        total = ok + self._outcomes.get("failure", 0)
        return round(ok / total, 4) if total else None


def evaluate_routing(
    router: Any,
    cases: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    """Run ``(task, expected_mode)`` cases and report per-mode accuracy.

    ``router`` is any object with a ``select(task) -> RoutingDecision`` method
    (the :class:`~kinetic_sdk.routing.router.ModelRouter`).
    """
    correct = 0
    total = 0
    per_mode_correct: dict[str, int] = {}
    per_mode_total: dict[str, int] = {}
    for task, expected in cases:
        try:
            decision = router.select(task)
        except Exception:  # noqa: BLE001 - an unroutable case is a miss
            total += 1
            continue
        total += 1
        mode = decision.mode.value if decision.mode else "?"
        per_mode_total[mode] = per_mode_total.get(mode, 0) + 1
        if mode == expected:
            correct += 1
            per_mode_correct[mode] = per_mode_correct.get(mode, 0) + 1
    accuracy = round(correct / total, 4) if total else None
    per_mode = {
        mode: (round(per_mode_correct.get(mode, 0) / count, 4), count)
        for mode, count in per_mode_total.items()
    }
    return {"total": total, "correct": correct, "accuracy": accuracy, "per_mode": per_mode}