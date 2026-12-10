"""Observability manager + client instrumentation (PR #187).

:class:`ObservabilityManager` owns the tracer, metric registry and exporters,
builds safe events from the current :class:`ObservabilityContext`, and can wrap
an :class:`~kinetic_sdk.llm.client.LLMClient` with :meth:`instrument` to emit
request lifecycle / provider events and spans without changing the client's
contract. Telemetry is best-effort: any observer failure is caught and never
breaks LLM execution.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Mapping, Sequence

from kinetic_sdk.llm.client import AsyncLLMClient, LLMClient
from kinetic_sdk.llm.observability import (  # noqa: F401  (intra-package imports)
    context as _context,
)
from kinetic_sdk.llm.observability.config import ObservabilityConfig
from kinetic_sdk.llm.observability.context import (
    ObservabilityContext,
    current_context,
)
from kinetic_sdk.llm.observability.diagnostics import ErrorDiagnostics
from kinetic_sdk.llm.observability.events import (
    PROVIDER_STREAM_COMPLETED,
    PROVIDER_STREAM_INTERRUPTED,
    PROVIDER_STREAM_STARTED,
    REQUEST_CANCELLED,
    REQUEST_COMPLETED,
    REQUEST_FAILED,
    REQUEST_STARTED,
    EventSink,
    ObservabilityEvent,
    safe_attributes,
)
from kinetic_sdk.llm.observability.exporters import Exporter
from kinetic_sdk.llm.observability.metrics import MetricRegistry
from kinetic_sdk.llm.observability.tracing import Span, SpanKind, SpanTracer


class _MetricsCollector(EventSink):
    """Best-effort event -> metric mapping (safe labels only)."""

    def __init__(self, metrics: MetricRegistry) -> None:
        self._m = metrics

    def accept(self, event: ObservabilityEvent) -> None:
        try:
            self._update(event)
        except Exception:  # noqa: BLE001 - metrics must never break execution
            pass

    def _update(self, event: ObservabilityEvent) -> None:
        attrs = event.attributes
        if event.event_type == "REQUEST_STARTED":
            self._m.counter("requests").inc(1)
            self._m.gauge("requests_active").set(self._active())
        elif event.event_type in ("REQUEST_COMPLETED", "REQUEST_FAILED", "REQUEST_CANCELLED"):
            self._m.counter("requests_" + event.event_type.split("_", 1)[1].lower()).inc(1)
            self._m.gauge("requests_active").set(self._active())
            if event.duration_ms is not None:
                self._m.histogram("latency_ms").record(event.duration_ms)
        elif event.event_type == "PROVIDER_RESPONSE_RECEIVED" and event.duration_ms is not None:
            self._m.histogram("provider_latency_ms").record(event.duration_ms)
        elif event.event_type == "RETRY_STARTED":
            self._m.counter("retries").inc(1)
        elif event.event_type == "FALLBACK_STARTED":
            self._m.counter("fallbacks").inc(1)
        elif event.event_type == "CIRCUIT_OPENED":
            self._m.counter("circuit_opens").inc(1)
        elif event.event_type == "TIMEOUT_OCCURRED":
            self._m.counter("timeouts").inc(1)
        elif event.event_type == "PROVIDER_ERROR":
            self._m.counter("provider_errors").inc(1)
        elif event.event_type == "USAGE_RECORDED":
            self._m.counter("usage_records").inc(1)
            if "actual_cost" in attrs and attrs["actual_cost"] is not None:
                try:
                    self._m.gauge("actual_cost").set(float(str(attrs["actual_cost"])))
                except (TypeError, ValueError):
                    pass

    def _active(self) -> float:
        return float(self._m.counter("requests").value - self._m.counter("requests_completed").value
                     - self._m.counter("requests_failed").value - self._m.counter("requests_cancelled").value)


class ObservabilityManager:
    def __init__(
        self,
        config: ObservabilityConfig | None = None,
        exporters: Sequence[Exporter] = (),
    ) -> None:
        self.config = config or ObservabilityConfig()
        self.metrics = MetricRegistry(max_metrics=self.config.max_metrics)
        self._collector = _MetricsCollector(self.metrics)
        self._exporters: list[Exporter] = list(exporters)
        self.tracer = SpanTracer(
            sampler=self.config.sampler,
            max_kept=self.config.span_max_kept,
            on_finish=self._export_span,
        )
        self._started = False

    # --- lifecycle --------------------------------------------------------

    def start(self) -> "ObservabilityManager":
        self._started = True
        return self

    def stop(self) -> None:
        self.flush()
        self.shutdown()

    def flush(self, timeout: float = 5.0) -> None:
        for exporter in self._exporters:
            try:
                exporter.flush(timeout=timeout)
            except Exception:  # noqa: BLE001
                pass

    def shutdown(self) -> None:
        for exporter in self._exporters:
            try:
                exporter.shutdown()
            except Exception:  # noqa: BLE001
                pass
        self._started = False

    def __enter__(self) -> "ObservabilityManager":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # --- context / events -------------------------------------------------

    def current_context(self) -> ObservabilityContext | None:
        return current_context()

    def emit(self, event_type: str, ctx: ObservabilityContext | None = None, **attributes: Any) -> ObservabilityEvent:
        ctx = ctx or current_context()
        event = self._build_event(event_type, ctx, **attributes)
        # Metrics always update (counters are never sampled away).
        self._collector.accept(event)
        if self.config.events_enabled:
            for exporter in self._exporters:
                try:
                    exporter.accept(event)
                except Exception:  # noqa: BLE001 - exporter never breaks execution
                    pass
        return event

    def _build_event(self, event_type: str, ctx: ObservabilityContext | None, **attributes: Any) -> ObservabilityEvent:
        duration = attributes.pop("duration_ms", None)
        status = attributes.pop("status", None)
        return ObservabilityEvent(
            event_type=event_type,
            request_id=ctx.request_id if ctx else "no-context",
            trace_id=ctx.trace_id if ctx else None,
            span_id=ctx.span_id if ctx else None,
            parent_span_id=ctx.parent_span_id if ctx else None,
            duration_ms=duration,
            status=status,
            attributes=safe_attributes(attributes),
        )

    # --- spans ------------------------------------------------------------

    def start_span(self, ctx: ObservabilityContext | None, name: str, *, kind: str = SpanKind.INTERNAL,
                   attributes: Mapping[str, Any] | None = None) -> Span:
        return self.tracer.start_span(ctx, name, kind=kind, attributes=attributes)

    def end_span(self, span: Span, *, status: str = "ok", error: str | None = None) -> Span:
        return self.tracer.end_span(span, status=status, error=error)

    def _export_span(self, span: Span) -> None:
        if not self.config.tracer_enabled:
            return
        event = ObservabilityEvent(
            event_type=f"SPAN_{span.status.upper()}",
            request_id=span.request_id,
            trace_id=span.trace_id,
            span_id=span.span_id,
            parent_span_id=span.parent_span_id,
            duration_ms=span.duration_ms,
            status=span.status,
            attributes=safe_attributes(span.to_dict().get("attributes", {})),
        )
        for exporter in self._exporters:
            try:
                exporter.accept(event)
            except Exception:  # noqa: BLE001
                pass

    # --- metrics ----------------------------------------------------------

    def metrics_snapshot(self) -> dict[str, Any]:
        return self.metrics.snapshot()

    # --- integration ------------------------------------------------------

    def instrument(self, client: Any) -> Any:
        """Wrap a sync :class:`LLMClient` to emit request/provider events.

        Also wired in METRICS-ONLY mode (tracing/events off): the wrapper emits
        into the metric collector without exporting events, so counters/latency
        still work.
        """
        if not (self.config.tracer_enabled or self.config.events_enabled
                or self.config.metrics_enabled):
            return client
        return _TracingLLMClient(client, self)

    def instrument_async(self, client: Any) -> Any:
        """Wrap an :class:`AsyncLLMClient` to emit lifecycle events (async).

        Preserves await/cancellation semantics; a sync client is bridged through
        ``SyncToAsyncLLMClient`` first. When observability is fully disabled the
        original client is returned unchanged.
        """
        if not (self.config.tracer_enabled or self.config.events_enabled
                or self.config.metrics_enabled):
            return client
        if isinstance(client, AsyncLLMClient):
            return _TracingAsyncLLMClient(client, self)
        from kinetic_sdk.llm.async_client import SyncToAsyncLLMClient

        return _TracingAsyncLLMClient(SyncToAsyncLLMClient(client), self)

    def diagnostics_for(self, exc: Exception, *, provider: str | None = None,
                        model: str | None = None, attempt_id: str | None = None) -> ErrorDiagnostics:
        return ErrorDiagnostics.from_exception(exc, provider=provider, model=model,
                                               attempt_id=attempt_id, failure_stage="provider")

    # --- cross-module integration (routing + governance) --------------------

    def record_routing(self, decision: Any, *, ctx: ObservabilityContext | None = None) -> None:
        """Emit routing events from a #185 :class:`RoutingDecision`."""
        from kinetic_sdk.llm.routing import RoutingDecision

        if not isinstance(decision, RoutingDecision):
            return
        if decision.selected:
            self.emit("MODEL_SELECTED", ctx,
                      provider=decision.selected_provider, model=decision.selected_model,
                      policy=decision.policy, candidate_count=decision.candidate_count,
                      rejected_count=len(decision.rejected))
        else:
            self.emit("ROUTING_REJECTED", ctx, policy=decision.policy,
                      candidate_count=decision.candidate_count, reason="no_model_selected")

    def record_governance(self, decision: Any, *, ctx: ObservabilityContext | None = None) -> None:
        """Emit governance events; authoritative accounting stays in #186."""
        from kinetic_sdk.llm.governance import GovernanceDecision

        if not isinstance(decision, GovernanceDecision):
            return
        if decision.allowed:
            self.emit("GOVERNANCE_AUTHORIZED", ctx,
                      estimated_cost=decision.estimated_cost,
                      reserved_scopes=list(decision.reserved),
                      policy_count=len(decision.policy_versions))
        else:
            self.emit("GOVERNANCE_REJECTED", ctx, reasons=list(decision.reasons))


class _TracingLLMClient(LLMClient):
    """Passthrough LLMClient that emits lifecycle events/spans (best-effort)."""

    def __init__(self, inner: LLMClient, manager: ObservabilityManager) -> None:
        self._inner = inner
        self._m = manager
        self.model = getattr(inner, "model", "unknown")

    def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        ctx = current_context()
        t0 = time.perf_counter()
        span = self._m.start_span(ctx, "llm.chat", kind=SpanKind.CLIENT,
                                  attributes={"provider": getattr(ctx, "provider", None),
                                              "model": getattr(ctx, "model", None)})
        self._m.emit("REQUEST_STARTED", ctx, operation="chat")
        try:
            response = self._inner.chat(messages, tools, system, **kwargs)
            self._m.end_span(span, status="ok")
            self._m.emit("REQUEST_COMPLETED", ctx, duration_ms=(time.perf_counter() - t0) * 1000,
                         output_tokens=response.usage.get("output_tokens"),
                         input_tokens=response.usage.get("input_tokens"))
            return response
        except Exception as exc:  # noqa: BLE001 - re-raise after recording
            diag = self._m.diagnostics_for(exc, provider=getattr(ctx, "provider", None),
                                           model=getattr(ctx, "model", None))
            self._m.end_span(span, status="error", error=diag.summary)
            self._m.emit("REQUEST_FAILED", ctx, duration_ms=(time.perf_counter() - t0) * 1000,
                         category=diag.category, retryable=diag.retryable)
            raise

    def chat_stream(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        ctx = current_context()
        self._m.emit("PROVIDER_STREAM_STARTED", ctx)
        try:
            yield from self._inner.chat_stream(messages, tools, system, **kwargs)
        except Exception as exc:  # noqa: BLE001
            diag = self._m.diagnostics_for(exc, provider=getattr(ctx, "provider", None),
                                           model=getattr(ctx, "model", None))
            self._m.emit("PROVIDER_STREAM_INTERRUPTED", ctx, category=diag.category)
            self._m.emit("REQUEST_FAILED", ctx, category=diag.category, retryable=diag.retryable)
            raise
        self._m.emit("PROVIDER_STREAM_COMPLETED", ctx)

    def count_tokens(self, text: str) -> int:
        if hasattr(self._inner, "count_tokens"):
            return self._inner.count_tokens(text)
        raise NotImplementedError(f"{type(self).__name__} cannot count tokens")


class _TracingAsyncLLMClient(AsyncLLMClient):
    """Async passthrough that emits lifecycle events/spans (best-effort)."""

    def __init__(self, inner: AsyncLLMClient, manager: ObservabilityManager) -> None:
        self._inner = inner
        self._m = manager
        self.model = getattr(inner, "model", "unknown")

    async def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        ctx = current_context()
        t0 = time.perf_counter()
        span = self._m.start_span(ctx, "llm.chat", kind=SpanKind.CLIENT,
                                  attributes={"provider": getattr(ctx, "provider", None),
                                              "model": getattr(ctx, "model", None)})
        self._m.emit(REQUEST_STARTED, ctx, operation="chat")
        try:
            response = await self._inner.chat(messages, tools, system, **kwargs)
            self._m.end_span(span, status="ok")
            self._m.emit(REQUEST_COMPLETED, ctx, duration_ms=(time.perf_counter() - t0) * 1000,
                         input_tokens=response.usage.get("input_tokens"),
                         output_tokens=response.usage.get("output_tokens"))
            return response
        except asyncio.CancelledError:
            self._m.end_span(span, status="error", error="cancelled")
            self._m.emit(REQUEST_CANCELLED, ctx, duration_ms=(time.perf_counter() - t0) * 1000,
                         category="cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - record then re-raise
            diag = self._m.diagnostics_for(exc, provider=getattr(ctx, "provider", None),
                                           model=getattr(ctx, "model", None))
            self._m.end_span(span, status="error", error=diag.summary)
            self._m.emit(REQUEST_FAILED, ctx, duration_ms=(time.perf_counter() - t0) * 1000,
                         category=diag.category, retryable=diag.retryable)
            raise

    async def chat_stream(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        ctx = current_context()
        self._m.emit(PROVIDER_STREAM_STARTED, ctx)
        try:
            async for event in self._inner.chat_stream(messages, tools, system, **kwargs):
                yield event
        except asyncio.CancelledError:
            self._m.emit(PROVIDER_STREAM_INTERRUPTED, ctx, category="cancelled")
            self._m.emit(REQUEST_CANCELLED, ctx, category="cancelled")
            raise
        except Exception as exc:  # noqa: BLE001
            diag = self._m.diagnostics_for(exc, provider=getattr(ctx, "provider", None),
                                           model=getattr(ctx, "model", None))
            self._m.emit(PROVIDER_STREAM_INTERRUPTED, ctx, category=diag.category)
            self._m.emit(REQUEST_FAILED, ctx, category=diag.category, retryable=diag.retryable)
            raise
        self._m.emit(PROVIDER_STREAM_COMPLETED, ctx)