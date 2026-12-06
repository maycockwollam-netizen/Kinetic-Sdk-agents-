"""Declarative retry policy: what deserves a retry, and how hard to back off.

The transient classifier stays in :mod:`kinetic_sdk.llm.client`
(:func:`~kinetic_sdk.llm.client._is_retryable`); this module layers the
*policy* on top of it:

* :class:`RetryBackoff` — a bounded exponential backoff with jitter.
* :func:`should_retry_tool` — refuses to auto-retry **non-idempotent** tools;
  a write-backed tool that already ran must not be re-executed on a transient
  failure unless the caller explicitly knows it is safe.

``Tool.idempotent`` (default ``True``) is read as an advisory marker; tools
that mutate state (git push, file_write, terminal commands, ...) should set it
``False`` so they are never silently re-run.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from kinetic_sdk.llm.client import _is_retryable

Rng = Callable[[float, float], float]


@dataclass(frozen=True)
class RetryBackoff:
    """Exponential backoff with full jitter, capped at ``max_delay``."""

    base_delay: float = 1.0
    max_delay: float = 30.0
    jitter: float = 0.25

    def __post_init__(self) -> None:
        if self.base_delay <= 0:
            raise ValueError("base_delay must be > 0")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if not 0 <= self.jitter <= 1:
            raise ValueError("jitter must be within [0, 1]")

    def delay(self, attempt: int, *, rng: Rng | None = None) -> float:
        """Seconds to wait before the *attempt*-th retry (0-based)."""
        if attempt < 0:
            raise ValueError("attempt must be >= 0")
        cap = min(self.base_delay * (2**attempt), self.max_delay)
        rng_fn = rng if rng is not None else random.uniform
        if self.jitter <= 0:
            return cap
        return max(0.0, rng_fn(cap * (1 - self.jitter), cap))


@dataclass(frozen=True)
class RetryDecision:
    retry: bool
    reason: str


def is_transient(exc: Exception) -> bool:
    """True when *exc* deserves a transient retry (LLM call)."""
    return _is_retryable(exc)


def should_retry_tool(
    *,
    transient: bool,
    idempotent: bool,
    retries_used: int,
    max_retries: int,
) -> RetryDecision:
    """Decide whether a *tool* failure should be auto-retried.

    Auto-retry is refused for: exceeded budgets, non-transient errors, and
    non-idempotent tools (never re-run a write that may have already taken
    effect). The caller decides what ``idempotent`` means per tool.
    """
    if retries_used >= max_retries:
        return RetryDecision(False, "max retries reached")
    if not transient:
        return RetryDecision(False, "error is not transient")
    if not idempotent:
        return RetryDecision(False, "non-idempotent tool must not be auto-retried")
    return RetryDecision(True, "transient and idempotent — retrying")


def tool_is_idempotent(tool: Any) -> bool:
    """Advisory idempotency of a :class:`~kinetic_sdk.tool.base.Tool`."""
    return bool(getattr(tool, "idempotent", True))


def max_retries_for_tool(tool: Any, default: int = 2) -> int:
    """Per-tool retry cap; ``tool.max_retries`` overrides the default."""
    value = getattr(tool, "max_retries", None)
    if value is None:
        return default
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else default
    except (TypeError, ValueError):
        return default