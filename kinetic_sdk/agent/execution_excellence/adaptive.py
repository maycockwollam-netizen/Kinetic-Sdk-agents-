"""M1/M2 — Adaptive execution & strategy + feedback integration.

Deterministic decision logic for *how* to continue given runtime feedback.
Reuses the baseline failure taxonomy (#190 recovery categories) and the
planning bounds (#189 ReplanningPolicy). It never executes; it only
produces decisions the caller routes through Agent Core / the scheduler.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from kinetic_sdk.agent.execution_excellence.context import ExecutionContext
from kinetic_sdk.agent.recovery import (
    RecoveryCategory,
    classify_tool_result,
    should_retry,
)
from kinetic_sdk.tool.base import ToolResult

__all__ = [
    "AdaptationDecision",
    "AdaptationStatus",
    "ExecutionStrategy",
    "FailureClass",
    "RuntimeFeedback",
    "AdaptiveEngine",
    "classify_feedback",
    "decide",
]


class ExecutionStrategy(str, Enum):
    SEQUENTIAL = "sequential"
    PARALLEL_ELIGIBLE = "parallel_eligible"
    DEPENDENCY_AWARE = "dependency_aware"
    RESOURCE_AWARE = "resource_aware"
    DEADLINE_AWARE = "deadline_aware"
    RECOVERY_AWARE = "recovery_aware"
    VERIFICATION_FIRST = "verification_first"


class AdaptationStatus(str, Enum):
    CONTINUE = "continue"
    REPLAN = "replan"
    RETRY = "retry"
    CHANGE_STRATEGY = "change_strategy"
    WAIT = "wait"
    REQUEST_APPROVAL = "request_approval"
    BLOCK = "block"
    COMPLETE = "complete"


class FailureClass(str, Enum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    PROVIDER = "provider"
    TOOL = "tool"
    INVALID_OUTPUT = "invalid_output"
    PERMISSION_DENIED = "permission_denied"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    VERIFICATION_FAILED = "verification_failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RuntimeFeedback:
    """Runtime feedback for the adaptation loop (M1.5)."""

    task_id: str
    step_id: str | None = None
    tool_name: str | None = None
    tool_result: ToolResult | None = None
    duration_seconds: float | None = None
    retry_count: int = 0
    verification_failed: bool = False
    verification_inconclusive: bool = False
    near_deadline: bool = False
    near_budget: bool = False
    strategy_effective: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "step_id": self.step_id,
            "tool_name": self.tool_name,
            "duration_seconds": self.duration_seconds,
            "retry_count": self.retry_count,
            "verification_failed": self.verification_failed,
            "near_deadline": self.near_deadline,
            "near_budget": self.near_budget,
            "strategy_effective": self.strategy_effective,
        }


@dataclass(frozen=True)
class AdaptationDecision:
    """A structured adaptive decision (M1.3)."""

    task_id: str
    status: AdaptationStatus
    step_id: str | None = None
    reason: str = ""
    evidence: tuple[str, ...] = ()
    strategy: ExecutionStrategy | None = None
    retry_allowed: bool = False
    timestamp_monotonic: float = 0.0
    expected_next: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "step_id": self.step_id,
            "status": self.status.value,
            "reason": self.reason,
            "strategy": self.strategy.value if self.strategy else None,
            "retry_allowed": self.retry_allowed,
        }


def classify_feedback(feedback: RuntimeFeedback) -> FailureClass:
    """Classify a runtime failure/outcome (reuses #190 taxonomy when possible)."""
    if feedback.tool_result is not None and feedback.tool_result.is_error:
        cat = classify_tool_result(feedback.tool_result)
        if cat is RecoveryCategory.PERMISSION_REJECTION:
            return FailureClass.PERMISSION_DENIED
        if cat is RecoveryCategory.TRANSIENT_FAILURE:
            return FailureClass.TRANSIENT
        if cat is RecoveryCategory.PERMANENT_FAILURE:
            return FailureClass.PERMANENT
        if cat is RecoveryCategory.PROVIDER_FAILURE:
            return FailureClass.PROVIDER
        return FailureClass.TOOL
    if feedback.verification_failed:
        return FailureClass.VERIFICATION_FAILED
    if feedback.near_deadline:
        return FailureClass.TIMEOUT
    if feedback.verification_inconclusive:
        return FailureClass.UNKNOWN
    return FailureClass.PERMANENT  # fallback: treat unknown error as non-retryable


class AdaptiveEngine:
    """Deterministic adaptation decisions from runtime feedback."""

    def __init__(self, max_adaptations: int = 5) -> None:
        self.max_adaptations = max_adaptations

    def decide(
        self,
        feedback: RuntimeFeedback,
        ctx: ExecutionContext,
        *,
        adapter_history: int = 0,
        strategy: ExecutionStrategy | None = None,
    ) -> AdaptationDecision:
        failure = classify_feedback(feedback)
        ts = round(time.monotonic(), 3)

        def _d(status, reason, evidence, retry=False, next_action="", strat=strategy):
            return AdaptationDecision(
                task_id=feedback.task_id, step_id=feedback.step_id, status=status,
                reason=reason, evidence=tuple(evidence), strategy=strat,
                retry_allowed=bool(retry), timestamp_monotonic=ts, expected_next=next_action,
            )

        if ctx.cancelled:
            return _d(AdaptationStatus.BLOCK, "cancelled", (), next_action="no next action")
        if ctx.is_exhausted():
            return _d(AdaptationStatus.BLOCK, "budget/deadline exhausted", (), next_action="halt and checkpoint")
        if adapter_history >= self.max_adaptations:
            return _d(AdaptationStatus.BLOCK, "adaptation budget exhausted", (), next_action="halt")

        if failure in (FailureClass.TRANSIENT, FailureClass.RATE_LIMIT, FailureClass.PROVIDER):
            retry_ok = (
                feedback.tool_result is not None
                and should_retry(classify_tool_result(feedback.tool_result))
            ) or failure in (FailureClass.RATE_LIMIT, FailureClass.PROVIDER)
            return _d(AdaptationStatus.RETRY,
                      f"{failure.value}; attempt {feedback.retry_count + 1}",
                      ("transient",), retry=retry_ok, next_action="incremented retry")

        if failure is FailureClass.PERMISSION_DENIED:
            return _d(AdaptationStatus.REQUEST_APPROVAL, "permission denied",
                      ("approval",), next_action="route to approval hooks")
        if failure is FailureClass.VERIFICATION_FAILED:
            return _d(AdaptationStatus.REPLAN, "verification failed; correct then re-verify",
                      ("replan affected step"), next_action="partial replan + re-verify")
        if failure is FailureClass.INVALID_OUTPUT:
            return _d(AdaptationStatus.REPLAN, "invalid output; adjust step", (), next_action="revise step")
        if failure is FailureClass.RESOURCE_EXHAUSTION:
            return _d(AdaptationStatus.BLOCK, "resource exhaustion", (), next_action="halt")
        if not feedback.strategy_effective:
            return _d(AdaptationStatus.CHANGE_STRATEGY, "strategy ineffective", (),
                      strat=ExecutionStrategy.DEPENDENCY_AWARE, next_action="pick safer strategy")
        return _d(AdaptationStatus.CONTINUE, "proceed", (), next_action="next step")


def decide(feedback: RuntimeFeedback, ctx: ExecutionContext, **kw) -> AdaptationDecision:
    return AdaptiveEngine().decide(feedback, ctx, **kw)