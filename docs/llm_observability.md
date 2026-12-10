# LLM Observability Engine (PR #187) — Reader

Run `examples/observability_evaluation.py` (fake client) to see it end-to-end.

## Responsibility
A dependency-free observability layer over the whole LLM Engine: context
propagation, structured events, tracing spans, metrics and exporters. It never
fails LLM execution and never leaks prompts/credentials. Monitors across the
#182-#186 layers by correlating on `ObservabilityContext` ids.

## Architecture
`kinetic_sdk/llm/observability/`:
- **context.py** — `ObservabilityContext` (request_id logical, attempt_id, span
  ids, provider/model, session/task/project/tenant, correlation_id) held in a
  `contextvars` variable (`current_context()` / `open_context(ctx)`), giving
  nested + concurrent-ish async isolation without any global dict.
- **events.py** — `ObservabilityEvent` (versioned, timestamped, correlated) +
  `EventSink`; `safe_attributes` redacts secret-like values and DROPS sensitive
  keys (prompt/completion/api_key/...). Schema v1. These are operational events,
  distinct from the durable Governance audit trail (no second usage ledger).
- **tracing.py** — `SpanTracer`/`Span` with parent-child links, status, span
  events, duration, bounded store (`max_kept`), `on_finish` export. Works
  without OpenTelemetry (OTel adapter is optional/out-of-scope).
- **sampling.py** — `Sampler`: Always / Never / Probabilistic (deterministic,
  keyed by trace id) / ErrorAware (never hide errors) / SlowRequest.
- **metrics.py** — `Counter` / `Gauge` / `Histogram` (bounded reservoir;
  percentiles p50/p90/p95/p99 are a **sample-based approximation**, documented)
  + `MetricRegistry` with a cardinality bound.
- **exporters.py** — `Exporter` ABC + `InMemoryExporter`, `JSONLExporter`,
  `CustomExporter`. Non-blocking bounded queue + daemon worker; on queue-full
  events are DROPPED (counted); failures isolated; `flush()`/`shutdown()`.
- **diagnostics.py** — `ErrorDiagnostics` from the PR #182 taxonomy (category/
  code/retryable/timeout/stage/safe summary); no second taxonomy.
- **config.py + manager.py** — `ObservabilityConfig`, `ObservabilityManager`
  (context mgr, `emit`, `start_span/end_span`, `metrics_snapshot`,
  `instrument(client)`, `diagnostics_for`, `record_routing`,
  `record_governance`), and `_TracingLLMClient` which wraps any sync
  `LLMClient` to emit request/provider events + spans.

## Context propagation
Use `with open_context(ctx):` around a request; child operations see it via
`current_context()`, retries attach `attempt_id`, fallbacks keep the trace. A
`with open_context(...)` in an async task is isolated from siblings.

## Event lifecycle
`manager.emit(event_type, ctx?, **attrs)` -> `ObservabilityEvent` -> metric
collector + exporters. `instrument(client)` emits REQUEST_STARTED /
REQUEST_COMPLETED (with usage) / REQUEST_FAILED / PROVIDER_STREAM_* and span
finish events automatically.

## Tracing
`mgr.tracer.span(ctx, name)` (or `mgr.start_span/end_span`) builds parent-child
spans; spans are sampled, bounded, and exported via `on_finish`.

## Metrics
Request (total/success/failed/cancelled), latency (total/provider, percentiles),
provider/model/routing/governance signals are aggregated by the manager's
collector from events. Snapshot via `mgr.metrics_snapshot()`. No request-id
labels (no cardinality explosion).

## Exporters / sampling / security
InMemory (tests/dev), JSONL (bounded queue, atomic-ish append), Custom (callback).
Non-blocking; exporter failure never reaches the caller. `safe_attributes`
prevents prompt/credential leakage; metrics labels never carry request ids or
raw tenant ids. Retention is operator-managed (bounded queues; spans bounded).

## Performance
Instrumentation adds O(1) per event (bounded queues, no global locks in the hot
path beyond per-metric short locks); spans are bounded; exporter writes are
offloaded to a daemon worker. NOT BENCHMARKED on realistic hardware in this PR.

## Extension points
- Custom `Exporter` (bounded queue, implement `_handle` / `accept`).
- `Sampler` subclasses.
- `MetricRegistry` + arbitrary metric names (bounded).
- `manager.instrument` around any `LLMClient`/provider adapter.

## Hardening (PR #188)
- Async instrumentation: `instrument_async(AsyncLLMClient)` (await preserved;
  cancellation -> `REQUEST_CANCELLED`), and METRICS-ONLY mode still instruments.
- Event integrity: `RESERVED_KEYS` (event/request_id/trace_id/...) cannot be
  overridden by metadata; `safe_attributes` drops them.
- Exporters: `InMemoryExporter(max_events=...)` is bounded (oldest dropped +
  counter); `_QueuedExporter` flush waits on a `_pending` counter (no dequeue/
  in-flight race); Resilience `AttemptObserver` failures are isolated.

## Limitations
- Percentiles are reservoir approximations (not exact).
- OpenTelemetry adapter not shipped (interface + optional io intended for a
  later PR); Prometheus exporter/dashboard out of scope.
- Spans are kept in memory (bounded) — persistent trace storage is out of scope.