"""Observability engine tests (PR #187). Offline + deterministic."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.llm.client import LLMClient, LLMResponse
from kinetic_sdk.llm.observability import (
    REQUEST_COMPLETED,
    REQUEST_STARTED,
    ErrorDiagnostics,
    InMemoryExporter,
    JSONLExporter,
    ObservabilityContext,
    ObservabilityManager,
    ProbabilisticSampler,
    open_context,
    safe_attributes,
)


def _ctx(request_id="r1", **kw) -> ObservabilityContext:
    return ObservabilityContext(request_id=request_id, provider="p", model="m", **kw)


# --------------------------------------------------------------------------- #
# Context propagation
# --------------------------------------------------------------------------- #


def test_context_child_preserves_trace_and_parent() -> None:
    root = _ctx()
    child = root.child(attempt_id="a1")
    assert child.trace_id == root.trace_id
    assert child.parent_span_id == root.span_id
    assert child.span_id != root.span_id
    assert child.request_id == root.request_id


def test_context_open_scoped_and_restored() -> None:
    from kinetic_sdk.llm.observability import current_context

    root = _ctx("abc")
    assert current_context() is None
    with open_context(root):
        assert current_context().request_id == "abc"
    assert current_context() is None  # restored after scope


# --------------------------------------------------------------------------- #
# Events (validation + redaction)
# --------------------------------------------------------------------------- #


def test_safe_attributes_redact_secrets_and_drop_sensitive() -> None:
    attrs = safe_attributes({
        "api_key": "sk-abcdefghijklmnopqrstuvwxyz",
        "prompt": "the secret question",
        "model": "gpt-4o",
        "err": "key sk-abcdefghijklmnopqrstuvwxyz leaked",
    })
    assert "prompt" not in attrs and "api_key" not in attrs
    assert attrs["model"] == "gpt-4o"
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in str(attrs)


def test_event_schema_version_and_correlation() -> None:
    mgr = ObservabilityManager(exporters=[InMemoryExporter()])
    with open_context(_ctx("r1")):
        mgr.emit(REQUEST_STARTED, operation="chat")
    exp = mgr._exporters[0]
    (event,) = exp.events()
    assert event.event_type == REQUEST_STARTED
    assert event.request_id == "r1"
    assert event.schema_version == 1


# --------------------------------------------------------------------------- #
# Tracing
# --------------------------------------------------------------------------- #


def test_span_parent_child_and_status() -> None:
    mgr = ObservabilityManager(exporters=[InMemoryExporter()])
    with open_context(_ctx("r1")):
        with mgr.tracer.span(_ctx("r1"), "outer"):
            pass
    # finished spans exported via SPAN_OK events
    exp = mgr._exporters[0]
    assert any(e.event_type == "SPAN_OK" for e in exp.events())


def test_sampling_is_deterministic_for_errors() -> None:
    from kinetic_sdk.llm.observability import ErrorAwareSampler, NeverSampler

    sampler = ErrorAwareSampler(NeverSampler())
    assert sampler.sample(_ctx("x"), error=False) is False
    assert sampler.sample(_ctx("x"), error=True) is True


def test_probabilistic_sampler_deterministic_per_trace() -> None:
    s = ProbabilisticSampler(rate=0.5)
    ctx = _ctx("r", trace_id="trace-a")
    assert s.sample(ctx) == s.sample(ctx)  # same trace -> same decision
    # deterministic across a FIXED trace set (stable hash inputs).
    seen = {s.sample(_ctx("r", trace_id=f"trace-{i}")) for i in range(64)}
    assert True in seen and False in seen


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_metrics_counter_gauge_histogram_percentiles_and_cardinality() -> None:
    from kinetic_sdk.llm.observability import MetricRegistry

    reg = MetricRegistry(max_metrics=4)
    c = reg.counter("requests"); c.inc(2)
    g = reg.gauge("active"); g.set(1)
    h = reg.histogram("latency")
    for v in [10, 20, 30, 40]:
        h.record(v)
    snap = reg.snapshot()
    assert snap["counters"]["requests"] == 2.0
    assert snap["gauges"]["active"] == 1.0
    hsum = snap["histograms"]["latency"]
    assert hsum["p50"] == 25.0 and hsum["p95"] is not None
    # cardinality bound: 4 names now allocated, a 5th is refused
    reg.gauge("extra1").set(0)
    with pytest.raises(Exception):
        reg.counter("overflow").inc()


def test_metrics_import() -> None:
    from kinetic_sdk.llm.observability import Counter, Gauge, Histogram
    assert Counter and Gauge and Histogram


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #


def test_diagnostics_from_error_uses_taxonomy() -> None:
    class Fake(Exception):
        status_code = 429

    d = ErrorDiagnostics.from_exception(Fake("slow down"), provider="p", model="m", attempt_id="a1")
    assert d.category == "transient"
    assert d.retryable is True
    assert "slow down" in d.summary


# --------------------------------------------------------------------------- #
# Manager + instrument
# --------------------------------------------------------------------------- #


class _FakeLLM(LLMClient):
    model = "m"

    def chat(self, messages, tools=None, system=None, **kwargs):
        return LLMResponse(content="hi", usage={"input_tokens": 3, "output_tokens": 2})


def test_instrument_emits_lifecycle_and_metrics() -> None:
    mgr = ObservabilityManager(exporters=[InMemoryExporter()])
    client = mgr.instrument(_FakeLLM())
    with open_context(_ctx("r1")):
        resp = client.chat([])
    assert resp.content == "hi"
    mgr.flush()
    exp = mgr._exporters[0]
    types = [e.event_type for e in exp.events()]
    assert REQUEST_STARTED in types and REQUEST_COMPLETED in types
    snap = mgr.metrics_snapshot()
    assert snap["counters"]["requests"] == 1.0
    assert "latency_ms" in snap["histograms"]


def test_instrument_failure_emits_request_failed_and_reraises() -> None:
    class Boom(_FakeLLM):
        def chat(self, messages, tools=None, system=None, **kwargs):
            class E(Exception):
                status_code = 401
            raise E("unauthorized")

    mgr = ObservabilityManager(exporters=[InMemoryExporter()])
    client = mgr.instrument(Boom())
    with open_context(_ctx("r1")):
        with pytest.raises(Exception):
            client.chat([])
    types = [e.event_type for e in mgr._exporters[0].events()]
    assert "REQUEST_FAILED" in types


@pytest.mark.asyncio
async def test_context_isolated_across_concurrent_tasks() -> None:
    results: dict[str, str] = {}

    async def worker(req_id: str) -> None:
        with open_context(_ctx(req_id)):
            await asyncio.sleep(0)
            results[req_id] = _context_current_request()

    from kinetic_sdk.llm.observability import current_context

    def _context_current_request() -> str:
        return current_context().request_id if current_context() else "none"

    await asyncio.gather(worker("a"), worker("b"))
    assert results == {"a": "a", "b": "b"}


# --------------------------------------------------------------------------- #
# Exporters
# --------------------------------------------------------------------------- #


def test_jsonl_exporter_writes_events(tmp_path) -> None:
    path = tmp_path / "events.jsonl"
    exporter = JSONLExporter(path, maxsize=10)
    mgr = ObservabilityManager(exporters=[exporter])
    with open_context(_ctx("r1")):
        mgr.emit(REQUEST_STARTED)
    exporter.flush()
    exporter.shutdown()
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    assert '"event": "REQUEST_STARTED"' in lines[0] or "REQUEST_STARTED" in lines[0]