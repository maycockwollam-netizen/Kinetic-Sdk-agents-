"""Fault-injection tests for the resilient wrapper clients (PR #183).

Deterministic fake providers (no network, no API keys): each fake raises
scripted provider errors or streams scripted events, and the suite proves the
retry / circuit / concurrency / fallback / streaming guarantees hold.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from kinetic_sdk.llm.capabilities import LLMModelCapabilities
from kinetic_sdk.llm.client import (
    AsyncLLMClient,
    LLMClient,
    LLMResponse,
    StreamEvent,
)
from kinetic_sdk.llm.errors import (
    AuthenticationError,
    ProviderUnavailableError,
    StreamInterruptedError,
    UnsupportedCapabilityError,
)
from kinetic_sdk.llm.resilience import (
    AsyncResilientLLMClient,
    CircuitOpenError,
    CircuitPolicy,
    ConcurrencyLimitError,
    ConcurrencyPolicy,
    DeadlineExceededError,
    Endpoint,
    ReliabilityPolicy,
    ResilientLLMClient,
    RetryPolicy,
    TimeoutPolicy,
)


def _status_error(status: int, msg: str = "boom", **attrs: object) -> Exception:
    inst = Exception(msg)
    inst.status_code = status  # type: ignore[attr-defined]
    for k, v in attrs.items():
        setattr(inst, k, v)
    return inst


class _FakeLLM(LLMClient):
    """Scripted sync fake: raises the first N errors (by status), then succeeds."""

    model = "p/model"

    def __init__(self, fails: list = (), *, stream_events=None, model: str = "p/model"):
        self.fails = list(fails)
        self.model = model
        self.calls = 0
        self._stream_events = stream_events

    def chat(self, messages=None, tools=None, system=None, **kwargs):
        self.calls += 1
        if self.fails:
            return self._raise(self.fails.pop(0))
        return LLMResponse(content=f"ok-{self.calls}")

    def _raise(self, spec):  # type: ignore[no-untyped-def]
        if isinstance(spec, Exception):
            raise spec
        raise _status_error(spec)

    def chat_stream(self, messages=None, tools=None, system=None, **kwargs):
        self.calls += 1
        if self.fails:
            first = self.fails.pop(0)
            if isinstance(first, type(NotImplementedError)) or isinstance(first, NotImplementedError):
                raise NotImplementedError("no stream")
            self._raise(first)
        if self._stream_events is not None:
            return iter(list(self._stream_events))
        return iter([StreamEvent(type="done", delta=LLMResponse(content="done"))])


def _policy(**kw) -> ReliabilityPolicy:
    base = dict(
        retry=RetryPolicy(max_attempts=3, base_delay=0.001, max_delay=0.01),
    )
    base.update(kw)
    return ReliabilityPolicy(**base)


# --------------------------------------------------------------------------- #
# Sync — retry
# --------------------------------------------------------------------------- #


def test_sync_retry_then_success(monkeypatch) -> None:
    sleeps: list[float] = []

    def _ns(d):  # type: ignore[no-untyped-def]
        sleeps.append(d)

    monkeypatch.setattr("kinetic_sdk.llm.resilience.time.sleep", _ns)
    inner = _FakeLLM([429, 429])
    client = ResilientLLMClient(inner, provider="p", model="m")
    assert client.chat([]).content == "ok-3"
    assert inner.calls == 3
    assert len(sleeps) == 2  # backed off twice, no busy retry


def test_sync_retry_after_honored(monkeypatch) -> None:
    sleeps: list[float] = []

    def _ns(d):  # type: ignore[no-untyped-def]
        sleeps.append(d)

    monkeypatch.setattr("kinetic_sdk.llm.resilience.time.sleep", _ns)
    raw = _status_error(429, "slow down", retry_after=0.05)
    inner = _FakeLLM([raw, 429])
    client = ResilientLLMClient(inner, provider="p", model="m")
    client.chat([])
    # The only observed sleep must honour Retry-After (>= 0.05), not just backoff.
    assert sleeps and sleeps[0] >= 0.05


def test_sync_auth_not_retried() -> None:
    inner = _FakeLLM([401])
    client = ResilientLLMClient(inner, provider="p", model="m")
    with pytest.raises(AuthenticationError):
        client.chat([])
    assert inner.calls == 1  # never blindly retried


def test_sync_max_attempts_raises() -> None:
    inner = _FakeLLM([500] * 5)
    client = ResilientLLMClient(
        inner, provider="p", model="m", policy=_policy(retry=RetryPolicy(max_attempts=3, base_delay=0.001, max_delay=0.01))
    )
    with pytest.raises(ProviderUnavailableError):
        client.chat([])
    assert inner.calls == 3


def test_sync_retry_budget_stops_early() -> None:
    # Inner takes 0.02s per attempt; budget 0.01 -> the retry loop must stop
    # well before max_attempts is reached.
    class _Slow(_FakeLLM):
        def chat(self, messages=None, tools=None, system=None, **kwargs):
            self.calls += 1
            time.sleep(0.02)
            raise _status_error(500)

    inner = _Slow([500])
    client = ResilientLLMClient(
        inner, provider="p", model="m",
        policy=_policy(retry=RetryPolicy(max_attempts=10, base_delay=0.001, max_delay=0.01, retry_budget=0.005)),
    )
    with pytest.raises((DeadlineExceededError, ProviderUnavailableError)):
        client.chat([])
    # Budget stopped it long before max_attempts (10) could be used.
    assert inner.calls <= 2


# --------------------------------------------------------------------------- #
# Sync — fallback
# --------------------------------------------------------------------------- #


def test_sync_fallback_after_max_attempts() -> None:
    primary = _FakeLLM([500, 500])
    fallback = _FakeLLM([], model="fallback-model")
    client = ResilientLLMClient(
        primary, provider="p", model="m",
        fallbacks=[Endpoint(fallback, "fb", "fallback-model")],
        policy=_policy(retry=RetryPolicy(max_attempts=2, base_delay=0.001, max_delay=0.01)),
    )
    assert client.chat([]).content == "ok-1"
    assert primary.calls == 2  # exhausted primary attempts before fallback
    assert fallback.calls == 1


def test_sync_never_falls_back_to_same_endpoint() -> None:
    primary = _FakeLLM([500] * 10)
    # A "fallback" that is actually the SAME provider+model must be deduped.
    duplicate = _FakeLLM([], model="m")
    client = ResilientLLMClient(
        primary, provider="p", model="m",
        fallbacks=[Endpoint(duplicate, "p", "m")],
        policy=_policy(retry=RetryPolicy(max_attempts=2, base_delay=0.001, max_delay=0.01)),
    )
    with pytest.raises(ProviderUnavailableError):
        client.chat([])
    assert duplicate.calls == 0  # never routed to itself


def test_sync_capability_skip_to_fallback() -> None:
    primary = _FakeLLM([])
    fallback = _FakeLLM([], model="fb")
    primary_caps = LLMModelCapabilities(supports_tool_calling=False)
    client = ResilientLLMClient(
        primary, provider="p", model="m", capabilities=primary_caps,
        fallbacks=[Endpoint(fallback, "fb", "fallback-model")],
        policy=_policy(),
    )
    resp = client.chat([], tools=[{"name": "x"}])
    assert resp.content.startswith("ok-")
    assert primary.calls == 0  # skipped — lacks tool_calling
    assert fallback.calls == 1


def test_sync_capability_missing_raises_without_fallback() -> None:
    inner = _FakeLLM([])
    client = ResilientLLMClient(
        inner, provider="p", model="m",
        capabilities=LLMModelCapabilities(supports_tool_calling=False),
        policy=_policy(),
    )
    with pytest.raises(UnsupportedCapabilityError):
        client.chat([], tools=[{"name": "x"}])


# --------------------------------------------------------------------------- #
# Sync — circuit + concurrency
# --------------------------------------------------------------------------- #


def test_sync_circuit_open_refused_fast() -> None:
    inner = _FakeLLM([500])
    client = ResilientLLMClient(
        inner, provider="p", model="m",
        policy=_policy(circuit=CircuitPolicy(failure_threshold=1, recovery_timeout=30),
                       retry=RetryPolicy(max_attempts=1)),
    )
    with pytest.raises(ProviderUnavailableError):
        client.chat([])
    # Next request is refused fast (circuit open), before touching the provider.
    with pytest.raises(CircuitOpenError):
        client.chat([])
    assert inner.calls == 1


def test_sync_auth_does_not_open_circuit() -> None:
    inner = _FakeLLM([401, 401, 401])
    client = ResilientLLMClient(
        inner, provider="p", model="m",
        policy=_policy(circuit=CircuitPolicy(failure_threshold=1, recovery_timeout=30),
                       retry=RetryPolicy(max_attempts=1)),
    )
    for _ in range(3):
        with pytest.raises(AuthenticationError):
            client.chat([])
    # Circuit never opened by non-recoverable errors -> still reaches provider.
    assert inner.calls == 3


def test_sync_concurrency_queue_full_rejects() -> None:
    gate = threading.Event()

    class _Blocking(_FakeLLM):
        def chat(self, messages=None, tools=None, system=None, **kwargs):
            gate.wait(timeout=5)
            return LLMResponse(content="done")

    inner = _Blocking([])
    client = ResilientLLMClient(
        inner, provider="p", model="m",
        policy=_policy(concurrency=ConcurrencyPolicy(max_concurrent=1, queue_limit=0)),
    )
    holder = threading.Thread(target=lambda: client.chat([]))
    holder.start()
    time.sleep(0.05)  # let the holder acquire the single permit
    try:
        with pytest.raises(ConcurrencyLimitError):
            client.chat([])  # rejected: slot busy + queue_limit=0
        assert inner.calls == 0  # refused before touching the provider
    finally:
        gate.set()
        holder.join()


# --------------------------------------------------------------------------- #
# Sync — streaming
# --------------------------------------------------------------------------- #


def test_sync_stream_delivers_events_without_duplicate() -> None:
    inner = _FakeLLM([], stream_events=[
        StreamEvent(type="text", delta="a"),
        StreamEvent(type="text", delta="b"),
        StreamEvent(type="done", delta=LLMResponse(content="ab")),
    ])
    client = ResilientLLMClient(inner, provider="p", model="m")
    seen = list(client.chat_stream([]))
    assert [e.type for e in seen] == ["text", "text", "done"]
    assert [e.delta for e in seen[:2]] == ["a", "b"]


def test_sync_stream_mid_stream_error_raises_interrupted() -> None:
    def gen():
        yield StreamEvent(type="text", delta="a")
        raise _status_error(503)

    inner = _FakeLLM([])
    inner.chat_stream = lambda *a, **k: gen()  # type: ignore[method-assign]
    client = ResilientLLMClient(inner, provider="p", model="m")
    it = client.chat_stream([])
    assert next(it).delta == "a"
    with pytest.raises(StreamInterruptedError):
        next(it)  # mid-stream -> no fallback, no replay, clear error


def test_sync_stream_fallback_before_first_event() -> None:
    failing = _FakeLLM([503, 503])
    fallback = _FakeLLM([], model="fb", stream_events=[
        StreamEvent(type="text", delta="fb"),
        StreamEvent(type="done", delta=LLMResponse(content="fb")),
    ])
    client = ResilientLLMClient(
        failing, provider="p", model="m",
        fallbacks=[Endpoint(fallback, "fb", "fallback-model")],
        policy=_policy(retry=RetryPolicy(max_attempts=2, base_delay=0.001, max_delay=0.01)),
    )
    deltas = [e.delta for e in client.chat_stream([]) if e.type == "text"]
    assert deltas == ["fb"]  # primary's pre-first-event failures fell back


def test_sync_stream_unsupported_endpoint_falls_back() -> None:
    no_stream = _FakeLLM([])
    no_stream.chat_stream = lambda *a, **k: (_ for _ in ()).throw(NotImplementedError())  # type: ignore[method-assign]
    fallback = _FakeLLM([], model="fb", stream_events=[StreamEvent(type="text", delta="fb")])
    client = ResilientLLMClient(
        no_stream, provider="p", model="m",
        fallbacks=[Endpoint(fallback, "fb", "fallback-model")],
        policy=_policy(),
    )
    assert [e.delta for e in client.chat_stream([]) if e.type == "text"] == ["fb"]


# --------------------------------------------------------------------------- #
# Async
# --------------------------------------------------------------------------- #


class _FakeAsyncLLM(AsyncLLMClient):
    model = "p/model"

    def __init__(self, fails: list = (), *, model: str = "p/model", stream=None,
                 hang: bool = False):
        self.fails = list(fails)
        self.model = model
        self.calls = 0
        self.stream = stream
        self.hang = hang
        self.stream_closed = False

    async def chat(self, messages=None, tools=None, system=None, **kwargs):
        self.calls += 1
        if self.hang:
            import asyncio
            await asyncio.sleep(60)
        if self.fails:
            raise _status_error(self.fails.pop(0))
        return LLMResponse(content=f"ok-{self.calls}")

    async def chat_stream(self, messages=None, tools=None, system=None, **kwargs):
        # Proper async generator (the ABC contract). The `finally` lets us
        # observe that the resilient wrapper closed THIS managed stream.
        self.calls += 1
        try:
            if self.fails:
                raise _status_error(self.fails.pop(0))
            if self.stream is not None:
                async for ev in self.stream:
                    yield ev
            else:
                yield StreamEvent(type="done", delta=LLMResponse())
        finally:
            self.stream_closed = True


@pytest.mark.asyncio
async def test_async_retry_then_success() -> None:
    inner = _FakeAsyncLLM([429, 429])
    client = AsyncResilientLLMClient(inner, provider="p", model="m", policy=_policy())
    assert (await client.chat([])).content == "ok-3"
    assert inner.calls == 3


@pytest.mark.asyncio
async def test_async_auth_not_retried() -> None:
    inner = _FakeAsyncLLM([401])
    client = AsyncResilientLLMClient(inner, provider="p", model="m", policy=_policy())
    with pytest.raises(AuthenticationError):
        await client.chat([])
    assert inner.calls == 1


@pytest.mark.asyncio
async def test_async_fallback_and_circuit() -> None:
    primary = _FakeAsyncLLM([500, 500])
    fallback = _FakeAsyncLLM([], model="fb")
    client = AsyncResilientLLMClient(
        primary, provider="p", model="m",
        fallbacks=[Endpoint(fallback, "fb", "fallback-model")],
        policy=_policy(retry=RetryPolicy(max_attempts=2, base_delay=0.001, max_delay=0.01)),
    )
    assert (await client.chat([])).content == "ok-1"
    assert primary.calls == 2 and fallback.calls == 1

    # Circuit opens after enough failures -> fast refusal.
    open_client = AsyncResilientLLMClient(
        _FakeAsyncLLM([500]), provider="p", model="m",
        policy=_policy(circuit=CircuitPolicy(failure_threshold=1, recovery_timeout=30),
                       retry=RetryPolicy(max_attempts=1)),
    )
    with pytest.raises(ProviderUnavailableError):
        await open_client.chat([])
    with pytest.raises(CircuitOpenError):
        await open_client.chat([])


@pytest.mark.asyncio
async def test_async_deadline_cancels_hanging_provider() -> None:
    inner = _FakeAsyncLLM([], hang=True)
    client = AsyncResilientLLMClient(
        inner, provider="p", model="m",
        policy=_policy(timeout=TimeoutPolicy(deadline=0.05, request=0.05),
                       retry=RetryPolicy(max_attempts=3, base_delay=0.001, max_delay=0.01)),
    )
    start = time.monotonic()
    with pytest.raises(DeadlineExceededError):
        await client.chat([])
    assert time.monotonic() - start < 2.0  # genuinely cancelled, no hang


@pytest.mark.asyncio
async def test_async_stream_mid_stream_raises_interrupted() -> None:
    async def stream():
        yield StreamEvent(type="text", delta="a")
        raise _status_error(503)

    inner = _FakeAsyncLLM([], stream=stream())
    client = AsyncResilientLLMClient(inner, provider="p", model="m", policy=_policy())
    it = client.chat_stream([])
    assert (await anext(it)).delta == "a"
    with pytest.raises(StreamInterruptedError):
        await anext(it)


class _Stream:
    """A provider async stream: one text event, then it hangs (pending)."""

    def __init__(self) -> None:
        self.closed = False
        self.n = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.n += 1
        if self.n == 1:
            return StreamEvent(type="text", delta="a")
        await asyncio.sleep(60)
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_async_stream_cancellation_closes_manager() -> None:
    provider_stream = _Stream()
    inner = _FakeAsyncLLM([], stream=provider_stream)
    client = AsyncResilientLLMClient(inner, provider="p", model="m", policy=_policy())
    consumed: list = []

    async def drain() -> None:
        async for ev in client.chat_stream([]):
            consumed.append(ev)

    task = asyncio.ensure_future(drain())
    # Wait until the first event has been delivered (stream now hangs on 2nd).
    for _ in range(200):
        if consumed:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert consumed[0].type == "text"
    # Cancellation propagated: the resilient wrapper aclose()d the managed
    # provider stream (its finally ran) — no hang, no leak.
    assert inner.stream_closed is True