"""Agent-level recovery taxonomy and policy (M4).

The audit (``recovery_analysis.md``, findings R-5/R-8) found that retry
behaviour in the loop is *implicit*: a tool failure is only retried when its
:class:`~kinetic_sdk.tool.base.ToolResult.failure_category` is ``TRANSIENT``.
A permission denial, a cancelled run and a checkpoint-corruption crash are
distinct failure classes that must be treated by *strategy*, not by accident.

This module makes that explicit and runtime-agnostic:

* :class:`RecoveryCategory` — one label per failure class (Part 5.5 list);
* :func:`recovery_strategy` — the per-category strategy table
  (retry / replan / resume / ask-approval / abort / no-op);
* type classifiers (:func:`classify_tool_result`, :func:`classify_exception`)
  that map real runtime objects to a category.

Design rules encoded here:

* permission rejection is NEVER retried like a network error;
* cancellation is NEVER resumed blindly (a fresh run or explicit signal);
* an operation whose prior side-effecting execution state is unknown is
  never auto-retried (at-least-once, never exactly-once — see ``ids.py``);
* checkpoint corruption aborts rather than looping.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from kinetic_sdk.security.redact import redact_secrets
from kinetic_sdk.tool.base import ToolFailureCategory, ToolResult

__all__ = [
    "RecoveryCategory",
    "RecoveryStrategy",
    "classify_exception",
    "classify_tool_result",
    "recovery_strategy",
    "should_retry",
]


class RecoveryCategory(str, Enum):
    """One label per failure class (Part 5.5)."""

    TRANSIENT_FAILURE = "transient_failure"
    PERMANENT_FAILURE = "permanent_failure"
    PROVIDER_FAILURE = "provider_failure"
    TOOL_FAILURE = "tool_failure"
    PERMISSION_REJECTION = "permission_rejection"
    CANCELLATION = "cancellation"
    PROCESS_INTERRUPTION = "process_interruption"
    CHECKPOINT_CORRUPTION = "checkpoint_corruption"
    UNKNOWN = "unknown"


class RecoveryStrategy(str, Enum):
    """The strategy applied to a failure class."""

    RETRY = "retry"
    REPLAN = "replan"
    RESUME = "resume"
    ASK_APPROVAL = "ask_approval"
    ABORT = "abort"
    NOOP = "noop"


#: The one table. Nothing may retry a category absent here.
_STRATEGY: dict[RecoveryCategory, RecoveryStrategy] = {
    RecoveryCategory.TRANSIENT_FAILURE: RecoveryStrategy.RETRY,
    RecoveryCategory.PROVIDER_FAILURE: RecoveryStrategy.RETRY,
    RecoveryCategory.PERMANENT_FAILURE: RecoveryStrategy.REPLAN,
    RecoveryCategory.TOOL_FAILURE: RecoveryStrategy.REPLAN,
    RecoveryCategory.PERMISSION_REJECTION: RecoveryStrategy.NOOP,
    RecoveryCategory.CANCELLATION: RecoveryStrategy.NOOP,
    RecoveryCategory.PROCESS_INTERRUPTION: RecoveryStrategy.RESUME,
    RecoveryCategory.CHECKPOINT_CORRUPTION: RecoveryStrategy.ABORT,
    RecoveryCategory.UNKNOWN: RecoveryStrategy.NOOP,
}


def recovery_strategy(category: RecoveryCategory | str) -> RecoveryStrategy:
    """Map a category to the strategy that governs it.

    Unknown categories are conservatively ``NOOP`` (no blind retry), never
    ``RETRY``.
    """
    try:
        cat = (
            category if isinstance(category, RecoveryCategory) else RecoveryCategory(category)
        )
    except ValueError:
        return RecoveryStrategy.NOOP
    return _STRATEGY.get(cat, RecoveryStrategy.NOOP)


def should_retry(category: RecoveryCategory | str) -> bool:
    """True only when the category's strategy is a bounded retry."""
    return recovery_strategy(category) is RecoveryStrategy.RETRY


def classify_tool_result(result: ToolResult) -> RecoveryCategory:
    """Classify a completed tool execution.

    Error results without a declared failure category default to
    ``TOOL_FAILURE`` (replan, not blind retry) — preserving today's behaviour
    where an unclassified failure is executed exactly once.
    """
    if not result.is_error:
        return RecoveryCategory.TRANSIENT_FAILURE  # success: no recovery needed
    if result.failure_category is ToolFailureCategory.TRANSIENT:
        return RecoveryCategory.TRANSIENT_FAILURE
    if result.failure_category is ToolFailureCategory.PERMANENT:
        return RecoveryCategory.PERMANENT_FAILURE
    return RecoveryCategory.TOOL_FAILURE


def classify_exception(exc: BaseException, *, redact: bool = True) -> RecoveryCategory:
    """Classify an exception into a recovery category.

    Understands the LLM error taxonomy (``llm/errors``) via duck typing so
    this module stays dependency-lean: a provider exception carrying
    ``category`` (permanent/transient clusters) maps to ``PROVIDER_FAILURE``
    or ``PERMANENT_FAILURE``. ``redact`` scrubs the message when the caller
    stores it.
    """
    cls_name = type(exc).__name__
    category = getattr(exc, "category", None)
    if isinstance(category, str):
        lowered = category.lower()
        if "transient" in lowered:
            return RecoveryCategory.PROVIDER_FAILURE
        if "permanent" in lowered:
            return RecoveryCategory.PERMANENT_FAILURE
        if "ratelimit" in lowered or "timeout" in lowered:
            return RecoveryCategory.PROVIDER_FAILURE
    lowered_class = cls_name.lower()
    for needle in ("timeout", "ratelimit", "connection", "unavailable", "transport"):
        if needle in lowered_class:
            return RecoveryCategory.PROVIDER_FAILURE
    if "checkpoint" in lowered_class or "corrupt" in lowered_class:
        return RecoveryCategory.CHECKPOINT_CORRUPTION
    # CancelledError-like classes (asyncio + frameworks) must not become a
    # provider failure; they are a deliberate cancellation.
    if "cancelled" in lowered_class:
        return RecoveryCategory.CANCELLATION
    if "interrupt" in lowered_class:
        return RecoveryCategory.PROCESS_INTERRUPTION
    # A raised permission/denied error is still a permission rejection.
    if "permission" in lowered_class or "denied" in lowered_class or "forbidden" in lowered_class:
        return RecoveryCategory.PERMISSION_REJECTION
    return RecoveryCategory.TOOL_FAILURE


def describe(category: RecoveryCategory | str) -> dict[str, Any]:
    """Human/machine summary for observability (never secrets)."""
    cat = category if isinstance(category, RecoveryCategory) else RecoveryCategory(category)
    return {
        "category": cat.value,
        "strategy": recovery_strategy(cat).value,
        "retryable": should_retry(cat),
        "message": redact_secrets(_MESSAGES.get(cat, "no strategy message")),
    }


_MESSAGES: dict[RecoveryCategory, str] = {
    RecoveryCategory.TRANSIENT_FAILURE: "transient failure; bounded retry applies",
    RecoveryCategory.PERMANENT_FAILURE: "permanent failure; replan the approach",
    RecoveryCategory.PROVIDER_FAILURE: "provider failure; bounded retry applies",
    RecoveryCategory.TOOL_FAILURE: "tool failure; replan the step",
    RecoveryCategory.PERMISSION_REJECTION: "permission rejection; never auto-retried",
    RecoveryCategory.CANCELLATION: "cancelled by request; not resumed blindly",
    RecoveryCategory.PROCESS_INTERRUPTION: "process interrupted; resume from a valid checkpoint",
    RecoveryCategory.CHECKPOINT_CORRUPTION: "checkpoint corrupt; abort rather than loop",
    RecoveryCategory.UNKNOWN: "unclassified failure; no blind retry",
}