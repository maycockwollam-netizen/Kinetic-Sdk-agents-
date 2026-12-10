"""Distributed-tracing foundation, no external dependency (PR #187).

:class:`SpanTracer` records :class:`Span` objects with parent-child links,
attributes, span events, status and duration. It works without OpenTelemetry;
an optional OTel adapter (out of scope here) would map these shapes.

Spans are NOT stored forever: the tracer keeps a bounded ring of finished spans
(``max_kept``) so memory is bounded. Finished spans are handed to a callback
(``on_finish``) so a manager can export them.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional

from kinetic_sdk.llm.observability.context import ObservabilityContext, open_context
from kinetic_sdk.llm.observability.sampling import AlwaysSampler, Sampler


class SpanKind:
    INTERNAL = "internal"
    CLIENT = "client"
    SERVER = "server"
    PRODUCER = "producer"
    CONSUMER = "consumer"


@dataclass(frozen=True)
class SpanEvent:
    name: str
    attributes: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    request_id: str
    kind: str = SpanKind.INTERNAL
    start: float = field(default_factory=time.monotonic)
    end: float | None = None
    status: str = "unknown"  # ok | error | unknown
    error_message: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)

    @property
    def duration_ms(self) -> float | None:
        if self.end is None:
            return None
        return (self.end - self.start) * 1000.0

    def add_event(self, name: str, **attributes: Any) -> None:
        self.events.append(SpanEvent(name, attributes))

    def to_dict(self, *, include_timestamps: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "request_id": self.request_id,
            "kind": self.kind,
            "status": self.status,
            "duration_ms": self.duration_ms,
        }
        if self.error_message:
            data["error"] = self.error_message[:512]
        if self.attributes:
            from kinetic_sdk.llm.observability.events import safe_attributes
            data["attributes"] = safe_attributes(self.attributes)
        if self.events:
            data["events"] = [
                {
                    "name": e.name,
                    **dict(e.attributes),
                }
                for e in self.events
            ]
        return data


class SpanTracer:
    """Creates, links and stores spans (bounded, thread-safe)."""

    def __init__(
        self,
        sampler: Sampler | None = None,
        max_kept: int = 512,
        on_finish: Callable[[Span], None] | None = None,
    ) -> None:
        self.sampler = sampler or AlwaysSampler()
        self.max_kept = max_kept
        self._spans: dict[str, Span] = {}
        self._on_finish = on_finish
        self._lock = __import__("threading").Lock()

    def start_span(
        self,
        ctx: ObservabilityContext | None,
        name: str,
        *,
        kind: str = SpanKind.INTERNAL,
        attributes: Mapping[str, Any] | None = None,
    ) -> Span:
        """Start a child span under *ctx* (recorded only if sampled)."""
        sampled = self.sampler.sample(ctx, duration_ms=None)
        parent = ctx.span_id if ctx is not None else None
        trace = ctx.trace_id if ctx is not None else f"trace-{uuid.uuid4().hex}"
        request_id = ctx.request_id if ctx is not None else "unknown-request"
        span = Span(
            name=name, trace_id=trace, span_id=uuid.uuid4().hex,
            parent_span_id=parent, request_id=request_id, kind=kind,
            attributes={"recorded": sampled},
        )
        if attributes:
            span.attributes.update(dict(attributes))
        with self._lock:
            self._spans[span.span_id] = span
            self._trim()
        return span

    def end_span(self, span: Span, *, status: str = "ok", error: str | None = None) -> Span:
        """Finish *span*, record status, and export it via ``on_finish``."""
        span.end = time.monotonic()
        span.status = status
        span.error_message = error
        if span.attributes.get("recorded", True):
            if self._on_finish is not None:
                try:
                    self._on_finish(span)
                except Exception:  # noqa: BLE001 - telemetry must not break calls
                    pass
        with self._lock:
            self._spans[span.span_id] = span
        return span

    @contextmanager
    def span(
        self,
        ctx: ObservabilityContext | None,
        name: str,
        *,
        kind: str = SpanKind.INTERNAL,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[Span]:
        """Context-manager span that opens the child observability context."""
        span = self.start_span(ctx, name, kind=kind, attributes=attributes)
        child = ctx.child(span_id=span.span_id) if ctx is not None else ctx
        with open_context(child):
            try:
                yield span
            except Exception as exc:  # noqa: BLE001 - record + re-raise
                self.end_span(span, status="error", error=str(exc)[:512])
                raise
        if span.end is None:
            self.end_span(span, status="ok")

    def span_by_id(self, span_id: str) -> Optional[Span]:
        with self._lock:
            return self._spans.get(span_id)

    def finished(self) -> list[Span]:
        with self._lock:
            return [s for s in self._spans.values() if s.end is not None]

    def _trim(self) -> None:
        if len(self._spans) <= self.max_kept:
            return
        finished = [s for s in self._spans.values() if s.end is not None]
        if len(finished) > self.max_kept:
            # drop oldest finished spans by start time
            finished.sort(key=lambda s: s.start)
            for s in finished[: len(finished) - self.max_kept]:
                self._spans.pop(s.span_id, None)