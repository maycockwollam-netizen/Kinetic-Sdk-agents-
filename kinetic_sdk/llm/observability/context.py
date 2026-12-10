"""Observability context propagation (PR #187).

A :class:`ObservabilityContext` carries the correlation ids + identity that
travel with ONE logical request through every layer (governance, routing,
reliability, provider) and across retry/fallback attempts. It is stored in a
:mod:`contextvars` variable, so nested / concurrent / async work is isolated by
the Python runtime itself — there is NO global dictionary, and a child task
cannot leak its context into a sibling.

``request_id`` identifies the LOGICAL request; ``attempt_id`` identifies a
specific execution attempt; ``span_id`` is the current leaf span. Callers may
inject their own ids via a root context (never overwritten unless empty).
"""

from __future__ import annotations

import contextvars
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Mapping


def _new(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex}" if prefix else uuid.uuid4().hex


@dataclass(frozen=True)
class ObservabilityContext:
    """Correlation + identity for one logical LLM request."""

    request_id: str = field(default_factory=_new)
    trace_id: str = field(default_factory=lambda: _new("trace-"))
    span_id: str = field(default_factory=_new)
    parent_span_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None
    project_id: str | None = None
    tenant_id: str | None = None
    provider: str | None = None
    model: str | None = None
    attempt_id: str | None = None
    routing_decision_id: str | None = None
    governance_decision_id: str | None = None
    #: Caller-supplied correlation id, preserved verbatim (never overwritten).
    correlation_id: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def child(self, **changes: Any) -> "ObservabilityContext":
        """A nested scope: new leaf span, same trace/request/correlation ids."""
        base = replace(self, **changes)
        if "span_id" not in changes:
            base = replace(base, span_id=_new(), parent_span_id=self.span_id)
        return base

    def logical(self) -> "ObservabilityContext":
        """Root of this logical request (attempt_id cleared)."""
        return replace(
            self, attempt_id=None,
            span_id=self.trace_id, parent_span_id=None,  # trace root
        )


_current: contextvars.ContextVar[ObservabilityContext | None] = contextvars.ContextVar(
    "kinetic_obs_ctx", default=None
)


def current_context() -> ObservabilityContext | None:
    """The context active on this thread / asyncio task (or ``None``)."""
    return _current.get()


@contextmanager
def open_context(ctx: ObservabilityContext | None) -> Iterator[ObservabilityContext | None]:
    """Enter *ctx* for the current execution scope, restoring the previous one.

    contextvars makes this safe for nested spans and concurrent asyncio tasks.
    """
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)