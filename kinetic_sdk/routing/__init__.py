"""Intelligent model routing: modes, task classification, selection, cost guard.

Routing builds on the Provider Manager (``kinetic_sdk.provider``) and reuses
the existing classifier contract (``kinetic-agent-v1`` SIMPLE/COMPLEX) without
changing it. It never modifies the Agent loop; it only *chooses a model* for
the composable runtime (the TUI rebuilds the agent with the chosen model, and
the existing ``LLMRegistry``/``FallbackLLMClient`` handle provider fallback).
"""

from kinetic_sdk.routing.cost import (
    CostEstimate,
    CostGuard,
    estimate_cost,
    is_usable_price,
)
from kinetic_sdk.routing.router import (
    Candidate,
    ModelRouter,
    RouterError,
    RoutingDecision,
    RoutingMode,
    classify_task_type,
)

__all__ = [
    "Candidate",
    "CostEstimate",
    "CostGuard",
    "ModelRouter",
    "RoutingDecision",
    "RoutingMode",
    "RouterError",
    "classify_task_type",
    "estimate_cost",
    "is_usable_price",
]
