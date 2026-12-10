"""Enterprise reliability & resilience for the LLM Engine (PR #183).

A provider-neutral orchestration layer that wraps ANY :class:`LLMClient` /
:class:`AsyncLLMClient` and adds, in one integrated execution path:

* **Circuit breaker** (CLOSED / OPEN / HALF_OPEN) keyed per provider+model.
* **Bounded concurrency** (per-provider, optional per-model) with a bounded
  wait queue and queue timeout.
* **Retry orchestration** (exponential backoff + jitter, max attempts, retry
  budget, Retry-After honouring) using the PR #182 error taxonomy so
  authentication / invalid requests are NEVER retried or trip the circuit.
* **Timeout / deadline**: per-attempt request timeout and an overall call
  deadline; async variants genuinely cancel via ``asyncio.wait_for``.
* **Fallback** to a configurable endpoint chain (with capability pre-checks,
  no loops, never the same provider+model), including streaming-safe rules
  (fallback only before the first event; once data flows, a mid-stream
  failure raises :class:`StreamInterruptedError` — never a transparent replay).
* **Provider health tracking** per provider+model and a provider aggregate.
* **Structured per-request / per-attempt metadata** for observability.

Design rules honoured:
* No rewrite of the engine — these are thin, correct wrappers that compose.
* No duplication: reuse :class:`~kinetic_sdk.llm.errors.LLMError` /
  :func:`~kinetic_sdk.llm.errors.is_retryable_error` /
  :func:`~kinetic_sdk.llm.errors.to_llm_error`,
  :class:`~kinetic_sdk.llm.retry_policy.RetryBackoff`, and
  :class:`~kinetic_sdk.llm.capabilities.LLMModelCapabilities`.
* ``litellm`` stays optional (this module imports none of it).
* No infinite retry, no duplicate-reply fallback, no swallowed cancellation
  (async cancellation propagates as a real cancellation).
* **Sync in-flight calls cannot be force-killed by the interpreter** — a
  sync ``chat`` timeout is enforced by the inner client's own timeout (or by
  the deadline that stops further attempts/fallbacks). The async twin uses
  ``asyncio.wait_for`` and can genuinely cancel. This is a documented platform
  limitation, not hidden.

When wrapping a self-retrying client (e.g. ``LiteLLMClient`` with its own
``max_retries``), construct the inner client with ``max_retries=0`` and an
empty fallback list so retries are orchestrated ONCE, here — otherwise you
get double retries (the rule against adapter+orchestration double retry).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Iterator, Sequence

from kinetic_sdk.llm.capabilities import (
    LLMModelCapabilities as _Capabilities,
)
from kinetic_sdk.llm.client import (
    AsyncLLMClient as _AsyncBase,
)
from kinetic_sdk.llm.client import (
    LLMClient as _LLMBase,
)
from kinetic_sdk.llm.client import (
    LLMResponse,
    StreamEvent,
)
from kinetic_sdk.llm.errors import (
    LLMError as _LLMError,
)
from kinetic_sdk.llm.errors import (
    is_retryable_error,
    to_llm_error,
)
from kinetic_sdk.llm.retry_policy import RetryBackoff

logger = logging.getLogger(__name__)


def _safe_notify(observer, info) -> None:
    """Call an AttemptObserver, NEVER letting its exception cross into
    provider execution/retry/circuit decisions (isolated diagnostics)."""
    if observer is None:
        return
    try:
        observer(info)
    except Exception:  # noqa: BLE001
        pass

# Re-exported for convenience (callers may want the PR#182 types).
LLMError = _LLMError


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TimeoutPolicy:
    """Timeout/deadline knobs (seconds). ``None`` disables a knob."""

    connect: float | None = None
    request: float | None = None
    stream_idle: float | None = None
    deadline: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("connect", self.connect),
            ("request", self.request),
            ("stream_idle", self.stream_idle),
            ("deadline", self.deadline),
        ):
            if value is not None and (not isinstance(value, (int, float)) or value <= 0):
                raise ValueError(f"timeout.{name} must be positive or None")


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retry policy used by the orchestration layer."""

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter: float = 0.25
    #: Optional wall-clock budget (seconds) for the retried attempts of one call.
    retry_budget: float | None = None
    honor_retry_after: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("retry.max_attempts must be >= 1")
        if self.base_delay <= 0 or self.max_delay <= 0:
            raise ValueError("retry delays must be positive")
        if self.max_delay < self.base_delay:
            raise ValueError("retry.max_delay must be >= retry.base_delay")
        if not 0 <= self.jitter <= 1:
            raise ValueError("retry.jitter must be within [0, 1]")
        if self.retry_budget is not None and self.retry_budget <= 0:
            raise ValueError("retry.retry_budget must be positive or None")


@dataclass(frozen=True)
class CircuitPolicy:
    """Circuit breaker thresholds."""

    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    half_open_probe_limit: int = 1

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("circuit.failure_threshold must be >= 1")
        if self.recovery_timeout <= 0:
            raise ValueError("circuit.recovery_timeout must be positive")
        if self.half_open_probe_limit < 1:
            raise ValueError("circuit.half_open_probe_limit must be >= 1")


@dataclass(frozen=True)
class ConcurrencyPolicy:
    """Bounded concurrency + admission control."""

    max_concurrent: int = 16
    queue_limit: int = 100
    queue_timeout: float = 10.0
    #: When True, admit per-model too (otherwise concurrency is per provider).
    per_model: bool = False

    def __post_init__(self) -> None:
        if self.max_concurrent < 1:
            raise ValueError("concurrency.max_concurrent must be >= 1")
        if self.queue_limit < 0:
            raise ValueError("concurrency.queue_limit must be >= 0")
        if self.queue_timeout <= 0:
            raise ValueError("concurrency.queue_timeout must be positive")


@dataclass(frozen=True)
class FallbackPolicy:
    """Fallback chain behaviour."""

    enabled: bool = True
    #: Reject endpoints that don't claim the requested capability (e.g. tools).
    check_capabilities: bool = True
    #: Hard cap on endpoints tried (prevents a pathological long chain).
    max_attempts: int = 4

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("fallback.max_attempts must be >= 1")


@dataclass(frozen=True)
class ReliabilityPolicy:
    """Single policy object for the whole resilience layer.

    Safe, conservative defaults. ``None``-wise idle knobs disable the feature.
    """

    retry: RetryPolicy = RetryPolicy()
    timeout: TimeoutPolicy = TimeoutPolicy()
    circuit: CircuitPolicy = CircuitPolicy()
    concurrency: ConcurrencyPolicy = ConcurrencyPolicy()
    fallback: FallbackPolicy = FallbackPolicy()

    def validate(self) -> None:
        for field_name in ("retry", "timeout", "circuit", "concurrency", "fallback"):
            getattr(self, field_name)  # dataclass __post_init__ already validated


# --------------------------------------------------------------------------- #
# Engine-side control exceptions (subclass the PR#182 taxonomy)
# --------------------------------------------------------------------------- #

_CATEGORY_TRANSIENT = "transient"


class CircuitOpenError(LLMError):
    """The circuit for a provider+model is OPEN; the call is refused fast."""

    retryable = True
    category = _CATEGORY_TRANSIENT


class ConcurrencyLimitError(LLMError):
    """Admission refused (queue full or queue timeout). Transient."""

    retryable = True
    category = _CATEGORY_TRANSIENT


class RetryBudgetExhaustedError(LLMError):
    """The retry budget / overall deadline was exhausted. Give up."""

    retryable = False
    category = "unknown"


class DeadlineExceededError(LLMError):
    """The overall deadline passed before completion."""

    retryable = False
    category = "unknown"


# --------------------------------------------------------------------------- #
# Provider identity
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProviderKey:
    """Identity key for circuit/health/concurrency accounting."""

    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}" if self.provider else self.model


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Three-state circuit breaker, thread-safe (single lock).

    Only *recoverable* failures trip it: an authentication or invalid-request
    error is recorded but never moves the circuit from CLOSED. This mirrors
    the "circuit must not open because of a non-recoverable request" rule.
    """

    def __init__(self, policy: CircuitPolicy) -> None:
        self._policy = policy
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_probes = 0

    def state(self) -> CircuitState:
        with self._lock:
            self._expire_if_due()  # transition OPEN -> HALF_OPEN lazily here
            return self._state

    def allow(self) -> bool:
        """Whether a new outbound request may proceed now.

        In CLOSED: yes. In OPEN: no (until the recovery window elapses). In
        HALF_OPEN: yes only if a probe slot is still free (bounded concurrency
        of probes, so no probing stampede).
        """
        now = time.monotonic()
        with self._lock:
            if self._state is CircuitState.CLOSED:
                return True
            if self._state is CircuitState.OPEN:
                opened_at = self._opened_at
                if opened_at is None or now - opened_at >= self._policy.recovery_timeout:
                    # Enter HALF_OPEN, reserve the first probe slot now.
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_probes = 1
                    self._failures = 0
                    return True
                return False
            # HALF_OPEN — bounded probes.
            if self._half_open_probes >= self._policy.half_open_probe_limit:
                return False
            self._half_open_probes += 1
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._half_open_probes = 0
            self._opened_at = None
            self._state = CircuitState.CLOSED

    def record_failure(self, *, recoverable: bool) -> None:
        """Record a failed outbound attempt.

        Non-recoverable failures (auth, invalid request) are ignored for
        circuit purposes — they must never open the circuit.
        """
        if not recoverable:
            return
        now = time.monotonic()
        with self._lock:
            # Once HALF_OPEN, one failed probe re-opens immediately.
            if self._state is CircuitState.HALF_OPEN or self._failures + 1 >= self._policy.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._half_open_probes = 0
                self._failures = 0
                return
            self._failures += 1

    def _expire_if_due(self) -> None:
        if self._state is not CircuitState.OPEN:
            return
        if self._opened_at is None:
            return
        if time.monotonic() - self._opened_at >= self._policy.recovery_timeout:
            self._state = CircuitState.HALF_OPEN
            self._half_open_probes = 0

    def report(self) -> CircuitState:
        """Read the current (effective) state for health tracking."""
        return self.state()


# --------------------------------------------------------------------------- #
# Provider health tracking
# --------------------------------------------------------------------------- #

#: Sliding-window atom used by :class:`ProviderHealth` (reset on expiry).
_EXPIRED_WINDOW_SENTINEL = -1


@dataclass(frozen=True)
class HealthSnapshot:
    """Point-in-time health numbers for one provider+model."""

    provider: str
    model: str
    success_count: int = 0
    failure_count: int = 0
    timeout_count: int = 0
    rate_limit_count: int = 0
    latency_ms: float | None = None
    last_success: float | None = None
    last_failure: float | None = None
    circuit_state: str | None = None


class ProviderHealth:
    """Running counters for a single provider+model (guarded by a lock)."""

    def __init__(self, key: ProviderKey) -> None:
        self._key = key
        self._lock = threading.Lock()
        self._success = 0
        self._failure = 0
        self._timeout = 0
        self._ratelimit = 0
        self._latency_ms: float | None = None
        self._last_success: float | None = None
        self._last_failure: float | None = None
        self._last_category: str | None = None

    def record(self, *, success: bool, latency_ms: float | None = None,
               category: str | None = None, timed_out: bool = False,
               rate_limited: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            if success:
                self._success += 1
                self._last_success = now
                self._latency_ms = latency_ms
                self._last_category = None
                return
            self._failure += 1
            self._last_failure = now
            self._last_category = category
            if timed_out:
                self._timeout += 1
            if rate_limited:
                self._ratelimit += 1

    def snapshot(self, circuit_state: str | None = None) -> HealthSnapshot:
        with self._lock:
            return HealthSnapshot(
                provider=self._key.provider,
                model=self._key.model,
                success_count=self._success,
                failure_count=self._failure,
                timeout_count=self._timeout,
                rate_limit_count=self._ratelimit,
                latency_ms=self._latency_ms,
                last_success=self._last_success,
                last_failure=self._last_failure,
                circuit_state=circuit_state,
            )


class ProviderHealthTracker:
    """Registry of per provider+model health, ready for a distributed backend.

    Thread-safe. Keeps per-model granularity so a single broken model does NOT
    mark every model of a provider unhealthy (the requirement). Provides a
    provider-level aggregate for observability only. In-memory only; the
    interface (``get`` / ``aggregate_provider`` / ``reset`` / ``expire``) is
    the seam for a future distributed health store.
    """

    def __init__(self, *, window_seconds: float | None = None) -> None:
        self._window = window_seconds
        self._lock = threading.Lock()
        self._health: dict[ProviderKey, ProviderHealth] = {}

    def get(self, key: ProviderKey) -> ProviderHealth:
        with self._lock:
            health = self._health.get(key)
            if health is None:
                health = ProviderHealth(key)
                self._health[key] = health
            return health

    def snapshot(self, key: ProviderKey, circuit_state: str | None = None) -> HealthSnapshot:
        self._expire(key)
        return self.get(key).snapshot(circuit_state=circuit_state)

    def aggregate_provider(self, provider: str) -> HealthSnapshot:
        """Sum health across every model of *provider* (observability only)."""
        with self._lock:
            keys = [k for k in self._health if k.provider == provider]
        success = failure = timeout = ratelimit = 0
        latencies: list[float] = []
        last_success = last_failure = None
        for key in keys:
            snap = self.get(key).snapshot()
            success += snap.success_count
            failure += snap.failure_count
            timeout += snap.timeout_count
            ratelimit += snap.rate_limit_count
            if snap.latency_ms is not None:
                latencies.append(snap.latency_ms)
            if last_success is None and snap.last_success is not None:
                last_success = snap.last_success
            if last_failure is None and snap.last_failure is not None:
                last_failure = snap.last_failure
        return HealthSnapshot(
            provider=provider,
            model="*",
            success_count=success,
            failure_count=failure,
            timeout_count=timeout,
            rate_limit_count=ratelimit,
            latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
            last_success=last_success,
            last_failure=last_failure,
        )

    def reset(self, key: ProviderKey) -> None:
        with self._lock:
            self._health.pop(key, None)

    def reset_provider(self, provider: str) -> None:
        with self._lock:
            for key in [k for k in self._health if k.provider == provider]:
                self._health.pop(key, None)

    def _expire(self, key: ProviderKey) -> None:
        """Drop stale entries beyond the sliding window (if configured)."""
        if self._window is None:
            return
        now = time.monotonic()
        with self._lock:
            health = self._health.get(key)
            if health is None:
                return
            last = health.snapshot().last_success or health.snapshot().last_failure
            if last is not None and now - last > self._window:
                self._health.pop(key, None)


# --------------------------------------------------------------------------- #
# Concurrency limiting
# --------------------------------------------------------------------------- #


class ConcurrencyLimiter:
    """Sync bounded concurrency with a bounded wait queue + queue timeout.

    Correct under cancellation/timeout: permits are only handed out in the
    critical section, and ``release`` is the single decrement path, so a
    permit can never leak. No polling — waiters sleep on a condition (no busy
    spin, no deadlock).
    """

    def __init__(self, policy: ConcurrencyPolicy) -> None:
        self._max = policy.max_concurrent
        self._queue_limit = policy.queue_limit
        self._queue_timeout = policy.queue_timeout
        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0

    def acquire(self, *, timeout: float | None = None) -> bool:
        """Block (up to *timeout* or ``queue_timeout``) for a permit.

        ``False`` means refused: the queue was full or the wait timed out. The
        caller must only call :meth:`release` after a ``True`` result.
        """
        deadline = time.monotonic() + (timeout if timeout is not None else self._queue_timeout)
        with self._cond:
            if self._active < self._max:
                # Fast path: a slot is free -> grant immediately (no queue).
                self._active += 1
                return True
            # Slot busy: join the bounded wait queue (or reject).
            if self._waiting >= self._queue_limit:
                return False
            self._waiting += 1
            try:
                while self._active >= self._max:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
                self._active += 1
                return True
            finally:
                self._waiting -= 1

    def release(self) -> None:
        with self._cond:
            self._active -= 1
            if self._active < 0:
                self._active = 0  # defensive: never negative
            self._cond.notify_all()


class AsyncConcurrencyLimiter:
    """Async twin of :class:`ConcurrencyLimiter` (asyncio-based).

    Cancellation-safe: if the caller is cancelled while waiting, the ``finally``
    releases the wait slot (and any granted permit) so nothing leaks.
    """

    def __init__(self, policy: ConcurrencyPolicy) -> None:
        self._max = policy.max_concurrent
        self._queue_limit = policy.queue_limit
        self._queue_timeout = policy.queue_timeout
        self._cond = asyncio.Condition()
        self._active = 0
        self._waiting = 0

    async def acquire(self, *, timeout: float | None = None) -> bool:
        """Await a permit up to *timeout* (or the policy queue timeout).

        ``False`` = refused (queue full or wait timed out). Cancellation-safe:
        if the caller is cancelled mid-wait, the ``finally`` frees the wait
        slot; a permit is only granted immediately before returning ``True``
        (no ``await`` in between), so no permit is ever granted-but-lost.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (timeout if timeout is not None else self._queue_timeout)
        async with self._cond:
            if self._active < self._max:
                # Fast path: a slot is free -> grant immediately (no queue).
                self._active += 1
                return True
            # Slot busy: join the bounded wait queue (or reject).
            if self._waiting >= self._queue_limit:
                return False
            self._waiting += 1
            try:
                while self._active >= self._max:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        return False
                    await asyncio.wait_for(self._cond.wait(), remaining)
                self._active += 1
                return True
            finally:
                self._waiting -= 1

    async def release(self) -> None:
        async with self._cond:
            self._active -= 1
            if self._active < 0:
                self._active = 0  # defensive: never negative
            self._cond.notify_all()


# --------------------------------------------------------------------------- #
# Endpoint + attempt metadata
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Endpoint:
    """One {client, identity, capability} in a fallback chain."""

    client: Any
    provider: str | None = None
    model: str = ""
    capabilities: _Capabilities | None = None

    @property
    def key(self) -> ProviderKey:
        return ProviderKey(provider=self.provider or self.model or "", model=self.model)


@dataclass
class AttemptInfo:
    """Structured per-request / per-attempt metadata (observability)."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    provider: str | None = None
    model: str | None = None
    attempt: int = 0
    endpoint_index: int = 0
    retry_reason: str | None = None
    fallback_reason: str | None = None
    timeout_reason: str | None = None
    circuit_state: str | None = None
    queue_duration_ms: float | None = None
    provider_latency_ms: float | None = None
    total_latency_ms: float | None = None
    outcome: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "provider": self.provider,
            "model": self.model,
            "attempt": self.attempt,
            "endpoint_index": self.endpoint_index,
            "retry_reason": self.retry_reason,
            "fallback_reason": self.fallback_reason,
            "timeout_reason": self.timeout_reason,
            "circuit_state": self.circuit_state,
            "queue_duration_ms": self.queue_duration_ms,
            "provider_latency_ms": self.provider_latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "outcome": self.outcome,
        }


# An optional callback so applications can forward attempts to OTel later.
AttemptObserver = Callable[[AttemptInfo], None]


# --------------------------------------------------------------------------- #
# Shared orchestration helpers
# --------------------------------------------------------------------------- #


def _retry_after_seconds(exc: Exception) -> float | None:
    """Return a provider-supplied Retry-After (seconds) if present.

    Walks the ``__cause__`` chain because :func:`to_llm_error` wraps the raw
    provider error into an :class:`LLMError` and the raw error is where a
    ``Retry-After`` header usually lives.
    """
    current: Exception | None = exc
    while current is not None:
        for attr in ("retry_after", "retryAfter", "Retry-After"):
            value = getattr(current, attr, None)
            if value is not None:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = None
                if value is not None and value > 0:
                    return value
        current = getattr(current, "__cause__", None)
    return None


def _category(exc: Exception) -> str | None:
    return getattr(exc, "category", None) or getattr(exc, "_llm_category", None)


def _log_attempt(info: AttemptInfo) -> None:
    logger.debug("llm attempt: %s", info.to_dict())


# --------------------------------------------------------------------------- #
# Sync resilient client
# --------------------------------------------------------------------------- #


class ResilientLLMClient(_LLMBase):
    """Wrap any :class:`LLMClient` with the reliability layer (sync).

    One logical request holds a single concurrency permit across all of its
    retries/fallbacks. Retry is orchestrated HERE — if the wrapped client
    self-retries (e.g. ``LiteLLMClient``'s own ``max_retries``), build the
    inner with ``max_retries=0`` to avoid double retries.
    """

    def __init__(
        self,
        client: _LLMBase,
        *,
        provider: str | None = None,
        model: str | None = None,
        capabilities: _Capabilities | None = None,
        fallbacks: Sequence[Endpoint | _LLMBase] = (),
        policy: ReliabilityPolicy | None = None,
        health: ProviderHealthTracker | None = None,
        observer: AttemptObserver | None = None,
    ) -> None:
        self._client = client
        self._provider = provider
        self._model = model if model is not None else str(getattr(client, "model", ""))
        self.model = self._model or "unknown"
        self._caps = capabilities
        self._policy = policy or ReliabilityPolicy()
        self._health = health if health is not None else ProviderHealthTracker()
        self._observer = observer
        self._lock = threading.Lock()
        self._breakers: dict[ProviderKey, CircuitBreaker] = {}
        self._limiters: dict[ProviderKey, ConcurrencyLimiter] = {}
        self._fallback_endpoints = tuple(
            ep if isinstance(ep, Endpoint) else Endpoint(ep, model=self._model)
            for ep in fallbacks
        )

    # --- identity / endpoints -----------------------------------------

    @property
    def key(self) -> ProviderKey:
        return ProviderKey(provider=self._provider or self._model or "", model=self._model)

    def _endpoints(self) -> list[Endpoint]:
        # Deduplicate by provider+model: never fall back to the SAME endpoint
        # twice / never to the current provider+model (no loop, no self-fallback).
        primary = Endpoint(self._client, self._provider, self._model, self._caps)
        seen: set[ProviderKey] = set()
        ordered: list[Endpoint] = []
        for ep in [primary, *self._fallback_endpoints]:
            if ep.key in seen:
                continue
            seen.add(ep.key)
            ordered.append(ep)
        return ordered

    def _breaker(self, key: ProviderKey) -> CircuitBreaker:
        with self._lock:
            b = self._breakers.get(key)
            if b is None:
                b = CircuitBreaker(self._policy.circuit)
                self._breakers[key] = b
            return b

    def _limiter_key(self, key: ProviderKey) -> ProviderKey:
        if self._policy.concurrency.per_model:
            return key
        return ProviderKey(provider=key.provider, model="*")

    def _limiter(self, key: ProviderKey) -> ConcurrencyLimiter:
        lim_key = self._limiter_key(key)
        with self._lock:
            lim = self._limiters.get(lim_key)
            if lim is None:
                lim = ConcurrencyLimiter(self._policy.concurrency)
                self._limiters[lim_key] = lim
            return lim

    @staticmethod
    def _missing_capability(endpoint: Endpoint, tools: Sequence[Any] | None) -> str | None:
        if not tools:
            return None
        caps = endpoint.capabilities
        if caps is None:
            return None  # unknown capability -> do not block
        if not caps.supports_tool_calling:
            return "tool_calling"
        return None

    # --- retry / timeout helpers ---------------------------------------

    def _request_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Add a per-attempt request timeout when configured and not overridden."""
        request_t = self._policy.timeout.request
        if request_t is not None and "timeout" not in kwargs:
            return {**kwargs, "timeout": request_t}
        return kwargs

    def _backoff_delay(self, attempt: int, wrapped: Exception) -> float:
        backoff = RetryBackoff(
            self._policy.retry.base_delay,
            self._policy.retry.max_delay,
            self._policy.retry.jitter,
        ).delay(attempt - 1)
        if self._policy.retry.honor_retry_after:
            ra = _retry_after_seconds(wrapped)
            if ra is not None and ra > 0:
                backoff = max(backoff, ra)
        return min(backoff, self._policy.retry.max_delay)

    # --- public API -----------------------------------------------------

    def chat(  # type: ignore[override]
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        info = AttemptInfo(provider=self._provider, model=self._model)
        start = time.monotonic()
        endpoints = self._endpoints()
        primary = endpoints[0]
        info.circuit_state = self._breaker(primary.key).state().value

        if not self._breaker(primary.key).allow():
            info.outcome = "circuit_open"
            return self._raise(info, CircuitOpenError(
                f"circuit open for {primary.key}; request refused fast"
            ))

        limiter = self._limiter(primary.key)
        admitted = limiter.acquire()
        if not admitted:
            info.outcome = "queue_refused"
            return self._raise(info, ConcurrencyLimitError(
                f"concurrency admitted refused for {primary.key}"
            ))
        info.queue_duration_ms = (time.monotonic() - start) * 1000
        try:
            return self._chat_with_retry(endpoints, messages, tools, system, kwargs, info, start)
        finally:
            limiter.release()

    def _raise(self, info: AttemptInfo, exc: Exception) -> LLMResponse:
        # helper that records the final outcome but always raises *exc*
        info.total_latency_ms = None
        _log_attempt(info)
        _safe_notify(self._observer, info)
        raise exc

    def _chat_with_retry(
        self,
        endpoints: list[Endpoint],
        messages: list[Any],
        tools: list[dict[str, Any]] | None,
        system: str | None,
        kwargs: dict[str, Any],
        info: AttemptInfo,
        start: float,
    ) -> LLMResponse:
        overall = start + self._policy.timeout.deadline if self._policy.timeout.deadline else None
        budget = start + self._policy.retry.retry_budget if self._policy.retry.retry_budget else None
        last_exc: Exception | None = None

        for ei, endpoint in enumerate(endpoints):
            info.endpoint_index = ei
            info.provider = endpoint.provider
            info.model = endpoint.model

            missing = self._missing_capability(endpoint, tools)
            if missing:
                if ei < len(endpoints) - 1:
                    info.fallback_reason = f"capability_missing:{missing}"
                    _log_attempt(info)
                    continue
                from kinetic_sdk.llm.errors import UnsupportedCapabilityError
                return self._raise(info, UnsupportedCapabilityError(
                    f"endpoint {endpoint.key} lacks capability {missing!r}"
                ))

            breaker = self._breaker(endpoint.key)
            info.circuit_state = breaker.state().value
            if not breaker.allow():
                info.retry_reason = "circuit_open"
                if ei < len(endpoints) - 1:
                    info.fallback_reason = "circuit_open"
                    _log_attempt(info)
                    continue
                return self._raise(info, CircuitOpenError(
                    f"circuit open for {endpoint.key}"
                ))

            req_kwargs = self._request_kwargs(kwargs)
            for attempt in range(1, self._policy.retry.max_attempts + 1):
                info.attempt = attempt
                info.retry_reason = None
                if (overall and time.monotonic() >= overall) or (budget and time.monotonic() >= budget):
                    return self._raise(info, DeadlineExceededError(
                        "overall deadline / retry budget exceeded"
                    ))
                attempt_start = time.monotonic()
                try:
                    response = endpoint.client.chat(messages, tools, system, **req_kwargs)
                    latency_ms = (time.monotonic() - attempt_start) * 1000
                    breaker.record_success()
                    self._health.get(endpoint.key).record(success=True, latency_ms=latency_ms)
                    info.provider_latency_ms = latency_ms
                    info.total_latency_ms = (time.monotonic() - start) * 1000
                    info.outcome = "success"
                    _log_attempt(info)
                    _safe_notify(self._observer, info)
                    return response
                except DeadlineExceededError:
                    raise
                except Exception as exc:  # noqa: BLE001 - classified below
                    wrapped = exc if isinstance(exc, _LLMError) else to_llm_error(exc, provider=endpoint.provider)
                    latency_ms = (time.monotonic() - attempt_start) * 1000
                    recoverable = is_retryable_error(wrapped)
                    breaker.record_failure(recoverable=recoverable)
                    self._health.get(endpoint.key).record(
                        success=False, latency_ms=latency_ms, category=wrapped.category,
                        timed_out=_is_timeout_type(wrapped),
                        rate_limited=_is_rate_limit_type(wrapped),
                    )
                    info.provider_latency_ms = latency_ms
                    info.retry_reason = f"{type(wrapped).__name__}:{wrapped.category}"
                    last_exc = wrapped

                    if not recoverable:
                        info.outcome = "permanent_error"
                        _log_attempt(info)
                        _safe_notify(self._observer, info)
                        raise wrapped

                    can_retry_here = attempt < self._policy.retry.max_attempts and self._still_viable(overall, budget)
                    if can_retry_here:
                        delay = self._backoff_delay(attempt, wrapped)
                        if delay > 0:
                            time.sleep(delay)
                        _log_attempt(info)
                        continue

                    if not self._still_viable(overall, budget):
                        # The deadline/budget is the reason we stop — say so.
                        de = DeadlineExceededError(f"{type(wrapped).__name__} after deadline")
                        de.__cause__ = wrapped
                        info.outcome = "deadline"
                        return self._raise(info, de)

                    # Attempts for this endpoint exhausted.
                    if ei < len(endpoints) - 1 and self._policy.fallback.enabled:
                        info.fallback_reason = f"{type(wrapped).__name__}"
                        _log_attempt(info)
                        break  # -> next endpoint
                    info.outcome = "exhausted"
                    _log_attempt(info)
                    _safe_notify(self._observer, info)
                    raise wrapped

        # Loop ended without returning (shouldn't normally happen).
        final_exc = last_exc or RuntimeError("resilience loop exhausted without result")
        return self._raise(info, final_exc)

    @staticmethod
    def _still_viable(overall: float | None, budget: float | None) -> bool:
        now = time.monotonic()
        return (overall is None or now < overall) and (budget is None or now < budget)

    def count_tokens(self, text: str) -> int:
        if hasattr(self._client, "count_tokens"):
            return self._client.count_tokens(text)
        raise NotImplementedError(f"{type(self).__name__} cannot count tokens")

    def chat_stream(  # type: ignore[override]
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> Iterator[StreamEvent]:
        yield from _sync_stream_runner(
            self, messages, tools, system, kwargs
        )


def _is_timeout_type(exc: Any) -> bool:
    from kinetic_sdk.llm.errors import LLMTimeoutError

    return isinstance(exc, LLMTimeoutError)


def _is_rate_limit_type(exc: Any) -> bool:
    from kinetic_sdk.llm.errors import RateLimitError

    return isinstance(exc, RateLimitError)


# --------------------------------------------------------------------------- #
# Sync streaming runner
# --------------------------------------------------------------------------- #


def _close_stream(inner_iter: Any) -> None:
    close = getattr(inner_iter, "close", None)
    if close is not None:
        try:
            close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass


def _sync_stream_to_start(
    endpoints: list[Endpoint],
    messages: list[Any],
    tools: list[dict[str, Any]] | None,
    system: str | None,
    kwargs: dict[str, Any],
    info: AttemptInfo,
    overall: float | None,
    budget: float | None,
    policy: ReliabilityPolicy,
    build: Any,
) -> tuple[Endpoint, Any, StreamEvent]:
    """Pick an endpoint and start its stream, returning the live iterator +
    its first event. Only STREAM CREATION failures retry / fallback here;
    once an event is produced the caller owns that stream exclusively."""
    from kinetic_sdk.llm.errors import StreamInterruptedError  # noqa: F401

    last_exc: Exception | None = None
    for ei, endpoint in enumerate(endpoints):
        info.endpoint_index = ei
        info.provider = endpoint.provider
        info.model = endpoint.model
        missing = build._missing_capability(endpoint, tools)
        if missing:
            if ei < len(endpoints) - 1:
                info.fallback_reason = f"capability_missing:{missing}"
                continue
            from kinetic_sdk.llm.errors import UnsupportedCapabilityError
            raise UnsupportedCapabilityError(f"endpoint {endpoint.key} lacks {missing!r}")

        breaker = build._breaker(endpoint.key)
        info.circuit_state = breaker.state().value
        if not breaker.allow():
            if ei < len(endpoints) - 1:
                info.fallback_reason = "circuit_open"
                continue
            raise CircuitOpenError(f"circuit open for {endpoint.key}")

        req_kwargs = build._request_kwargs(kwargs)
        for attempt in range(1, policy.retry.max_attempts + 1):
            info.attempt = attempt
            info.retry_reason = None
            if (overall and time.monotonic() >= overall) or (budget and time.monotonic() >= budget):
                raise DeadlineExceededError("overall deadline / retry budget exceeded")
            try:
                inner_iter = endpoint.client.chat_stream(messages, tools, system, **req_kwargs)
                first = next(inner_iter)
            except StopIteration:
                # Empty stream: treat as a successful no-op stream.
                return endpoint, inner_iter, StreamEvent(type="done", delta=LLMResponse())
            except NotImplementedError:
                # Endpoint does not stream -> capability skip to next endpoint.
                if ei < len(endpoints) - 1:
                    info.fallback_reason = "no_streaming"
                    break  # -> next endpoint (attempt loop ends; outer advances)
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                wrapped = exc if isinstance(exc, _LLMError) else to_llm_error(exc, provider=endpoint.provider)
                recoverable = is_retryable_error(wrapped)
                breaker.record_failure(recoverable=recoverable)
                info.retry_reason = f"{type(wrapped).__name__}:{wrapped.category}"
                last_exc = wrapped
                if not recoverable:
                    raise wrapped
                if attempt < policy.retry.max_attempts and build._still_viable(overall, budget):
                    delay = build._backoff_delay(attempt, wrapped)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                if ei < len(endpoints) - 1 and policy.fallback.enabled:
                    info.fallback_reason = f"{type(wrapped).__name__}"
                    break  # -> next endpoint
                info.outcome = "exhausted"
                raise wrapped
            else:
                # A real first event: commit to this stream.
                return endpoint, inner_iter, first
        # attempt loop exhausted via break without returning -> next endpoint
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("streaming fallback loop exhausted")


def _sync_stream_runner(
    resilient: "ResilientLLMClient",
    messages: list[Any],
    tools: list[dict[str, Any]] | None,
    system: str | None,
    kwargs: dict[str, Any],
) -> Iterator[StreamEvent]:
    from kinetic_sdk.llm.errors import StreamInterruptedError

    info = AttemptInfo(provider=resilient._provider, model=resilient._model)
    start = time.monotonic()
    endpoints = resilient._endpoints()
    primary = endpoints[0]
    info.circuit_state = resilient._breaker(primary.key).state().value
    if not resilient._breaker(primary.key).allow():
        info.outcome = "circuit_open"
        _log_attempt(info)
        raise CircuitOpenError(f"circuit open for {primary.key}")
    limiter = resilient._limiter(primary.key)
    if not limiter.acquire():
        info.outcome = "queue_refused"
        raise ConcurrencyLimitError(f"concurrency refused for {primary.key}")
    info.queue_duration_ms = (time.monotonic() - start) * 1000
    overall = start + resilient._policy.timeout.deadline if resilient._policy.timeout.deadline else None
    budget = start + resilient._policy.retry.retry_budget if resilient._policy.retry.retry_budget else None
    try:
        endpoint, inner_iter, first = _sync_stream_to_start(
            endpoints, messages, tools, system, kwargs, info, overall, budget,
            resilient._policy, resilient,
        )
        try:
            yield first
            for ev in inner_iter:
                try:
                    yield ev
                except GeneratorExit:
                    _close_stream(inner_iter)
                    raise
        except GeneratorExit:
            _close_stream(inner_iter)
            raise
        except Exception as exc:  # noqa: BLE001 - mid-stream failure, no replay
            wrapped = exc if isinstance(exc, _LLMError) else to_llm_error(exc, provider=endpoint.provider)
            resilient._health.get(endpoint.key).record(
                success=False, category=wrapped.category,
                timed_out=_is_timeout_type(wrapped), rate_limited=_is_rate_limit_type(wrapped),
            )
            resilient._breaker(endpoint.key).record_failure(recoverable=is_retryable_error(wrapped))
            info.outcome = "stream_interrupted"
            _log_attempt(info)
            raise StreamInterruptedError(
                f"stream interrupted after events on {endpoint.key}: {type(wrapped).__name__}"
            ) from wrapped
        else:
            resilient._breaker(endpoint.key).record_success()
            resilient._health.get(endpoint.key).record(success=True)
            info.outcome = "success"
            _log_attempt(info)
    finally:
        limiter.release()


# --------------------------------------------------------------------------- #
# Async streaming runner
# --------------------------------------------------------------------------- #


async def _async_stream_to_start(
    endpoints: list[Endpoint],
    messages: list[Any],
    tools: list[dict[str, Any]] | None,
    system: str | None,
    kwargs: dict[str, Any],
    info: AttemptInfo,
    overall: float | None,
    budget: float | None,
    policy: ReliabilityPolicy,
    build: Any,
) -> tuple[Endpoint, Any, StreamEvent]:
    """Async twin of :func:`_sync_stream_to_start`: pick an endpoint and start
    its stream (only stream CREATION retries/falls back — once the first event
    is produced the caller owns that stream exclusively)."""
    last_exc: Exception | None = None
    idle = policy.timeout.stream_idle
    for ei, endpoint in enumerate(endpoints):
        info.endpoint_index = ei
        info.provider = endpoint.provider
        info.model = endpoint.model
        missing = build._missing_capability(endpoint, tools)
        if missing:
            if ei < len(endpoints) - 1:
                info.fallback_reason = f"capability_missing:{missing}"
                continue
            from kinetic_sdk.llm.errors import UnsupportedCapabilityError
            raise UnsupportedCapabilityError(f"endpoint {endpoint.key} lacks {missing!r}")

        breaker = build._breaker(endpoint.key)
        info.circuit_state = breaker.state().value
        if not breaker.allow():
            if ei < len(endpoints) - 1:
                info.fallback_reason = "circuit_open"
                continue
            raise CircuitOpenError(f"circuit open for {endpoint.key}")

        req_kwargs = build._request_kwargs(kwargs)
        for attempt in range(1, policy.retry.max_attempts + 1):
            info.attempt = attempt
            info.retry_reason = None
            try:
                aiter = endpoint.client.chat_stream(messages, tools, system, **req_kwargs)
                first_ev, exhausted = await _peek(aiter=aiter, idle=idle)
                if exhausted or first_ev is None:  # empty stream
                    return endpoint, aiter, StreamEvent(type="done", delta=LLMResponse())
            except NotImplementedError:
                if ei < len(endpoints) - 1:
                    info.fallback_reason = "no_streaming"
                    break
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                wrapped = exc if isinstance(exc, _LLMError) else to_llm_error(exc, provider=endpoint.provider)
                recoverable = is_retryable_error(wrapped)
                breaker.record_failure(recoverable=recoverable)
                info.retry_reason = f"{type(wrapped).__name__}:{wrapped.category}"
                last_exc = wrapped
                if not recoverable:
                    raise wrapped
                if attempt < policy.retry.max_attempts:
                    delay = build._backoff_delay(attempt, wrapped)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                if ei < len(endpoints) - 1 and policy.fallback.enabled:
                    info.fallback_reason = f"{type(wrapped).__name__}"
                    break
                info.outcome = "exhausted"
                raise wrapped
            else:
                return endpoint, aiter, first_ev
        # break out of attempt loop -> next endpoint
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("async streaming fallback loop exhausted")


async def _peek(*, aiter: Any, idle: float | None) -> tuple[StreamEvent | None, bool]:
    """Await one item from *aiter* (first event peek). Return (event, exhausted)."""
    try:
        if idle is not None:
            ev = await asyncio.wait_for(anext(aiter), idle)
        else:
            ev = await anext(aiter)
        return ev, False
    except StopAsyncIteration:
        return None, True


# --------------------------------------------------------------------------- #
# Async resilient client
# --------------------------------------------------------------------------- #


class AsyncResilientLLMClient(_AsyncBase):
    """Async twin of :class:`ResilientLLMClient`.

    Same orchestration semantics; timeouts genuinely cancel the in-flight
    coroutine via ``asyncio.wait_for``, and stream idle timeouts apply while
    awaiting the next chunk (so cancellation/cleanup propagate to the provider).
    """

    def __init__(
        self,
        client: _AsyncBase,
        *,
        provider: str | None = None,
        model: str | None = None,
        capabilities: _Capabilities | None = None,
        fallbacks: Sequence[Endpoint | _AsyncBase] = (),
        policy: ReliabilityPolicy | None = None,
        health: ProviderHealthTracker | None = None,
        observer: AttemptObserver | None = None,
    ) -> None:
        self._client = client
        self._provider = provider
        self._model = model if model is not None else str(getattr(client, "model", ""))
        self.model = self._model or "unknown"
        self._caps = capabilities
        self._policy = policy or ReliabilityPolicy()
        self._health = health if health is not None else ProviderHealthTracker()
        self._observer = observer
        self._lock = threading.Lock()
        self._breakers: dict[ProviderKey, CircuitBreaker] = {}
        self._limiters: dict[ProviderKey, AsyncConcurrencyLimiter] = {}
        self._fallback_endpoints = tuple(
            ep if isinstance(ep, Endpoint) else Endpoint(ep, model=self._model)
            for ep in fallbacks
        )

    @property
    def key(self) -> ProviderKey:
        return ProviderKey(provider=self._provider or self._model or "", model=self._model)

    def _endpoints(self) -> list[Endpoint]:
        primary = Endpoint(self._client, self._provider, self._model, self._caps)
        seen: set[ProviderKey] = set()
        ordered: list[Endpoint] = []
        for ep in [primary, *self._fallback_endpoints]:
            if ep.key in seen:
                continue
            seen.add(ep.key)
            ordered.append(ep)
        return ordered

    def _breaker(self, key: ProviderKey) -> CircuitBreaker:
        with self._lock:
            b = self._breakers.get(key)
            if b is None:
                b = CircuitBreaker(self._policy.circuit)
                self._breakers[key] = b
            return b

    def _limiter_key(self, key: ProviderKey) -> ProviderKey:
        if self._policy.concurrency.per_model:
            return key
        return ProviderKey(provider=key.provider, model="*")

    async def _limiter(self, key: ProviderKey) -> AsyncConcurrencyLimiter:
        lim_key = self._limiter_key(key)
        with self._lock:
            lim = self._limiters.get(lim_key)
            if lim is None:
                lim = AsyncConcurrencyLimiter(self._policy.concurrency)
                self._limiters[lim_key] = lim
            return lim

    @staticmethod
    def _missing_capability(endpoint: Endpoint, tools: Sequence[Any] | None) -> str | None:
        if not tools:
            return None
        caps = endpoint.capabilities
        if caps is None:
            return None
        if not caps.supports_tool_calling:
            return "tool_calling"
        return None

    def _backoff_delay(self, attempt: int, wrapped: Exception) -> float:
        backoff = RetryBackoff(
            self._policy.retry.base_delay,
            self._policy.retry.max_delay,
            self._policy.retry.jitter,
        ).delay(attempt - 1)
        if self._policy.retry.honor_retry_after:
            ra = _retry_after_seconds(wrapped)
            if ra is not None and ra > 0:
                backoff = max(backoff, ra)
        return min(backoff, self._policy.retry.max_delay)

    async def chat(  # type: ignore[override]
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        info = AttemptInfo(provider=self._provider, model=self._model)
        start = time.monotonic()
        endpoints = self._endpoints()
        primary = endpoints[0]
        info.circuit_state = self._breaker(primary.key).state().value
        if not self._breaker(primary.key).allow():
            info.outcome = "circuit_open"
            _log_attempt(info)
            raise CircuitOpenError(f"circuit open for {primary.key}")
        limiter = await self._limiter(primary.key)
        admitted = await limiter.acquire()
        if not admitted:
            info.outcome = "queue_refused"
            _log_attempt(info)
            raise ConcurrencyLimitError(f"concurrency refused for {primary.key}")
        info.queue_duration_ms = (time.monotonic() - start) * 1000
        try:
            return await self._async_chat_with_retry(endpoints, messages, tools, system, kwargs, info, start)
        finally:
            await limiter.release()

    async def _async_chat_with_retry(
        self,
        endpoints: list[Endpoint],
        messages: list[Any],
        tools: list[dict[str, Any]] | None,
        system: str | None,
        kwargs: dict[str, Any],
        info: AttemptInfo,
        start: float,
    ) -> LLMResponse:
        overall = start + self._policy.timeout.deadline if self._policy.timeout.deadline else None
        budget = start + self._policy.retry.retry_budget if self._policy.retry.retry_budget else None
        loop = asyncio.get_running_loop()
        last_exc: Exception | None = None

        for ei, endpoint in enumerate(endpoints):
            info.endpoint_index = ei
            info.provider = endpoint.provider
            info.model = endpoint.model
            missing = self._missing_capability(endpoint, tools)
            if missing:
                if ei < len(endpoints) - 1:
                    info.fallback_reason = f"capability_missing:{missing}"
                    _log_attempt(info)
                    continue
                from kinetic_sdk.llm.errors import UnsupportedCapabilityError
                info.outcome = "permanent_error"
                _log_attempt(info)
                raise UnsupportedCapabilityError(f"endpoint {endpoint.key} lacks {missing!r}")

            breaker = self._breaker(endpoint.key)
            info.circuit_state = breaker.state().value
            if not breaker.allow():
                info.retry_reason = "circuit_open"
                if ei < len(endpoints) - 1:
                    info.fallback_reason = "circuit_open"
                    _log_attempt(info)
                    continue
                info.outcome = "circuit_open"
                _log_attempt(info)
                raise CircuitOpenError(f"circuit open for {endpoint.key}")

            req_kwargs = self._request_kwargs(kwargs)
            for attempt in range(1, self._policy.retry.max_attempts + 1):
                info.attempt = attempt
                info.retry_reason = None
                remaining = self._remaining(overall, budget, loop)
                if remaining is not None and remaining <= 0:
                    info.outcome = "deadline"
                    _log_attempt(info)
                    raise DeadlineExceededError("overall deadline / retry budget exceeded")
                attempt_start = time.monotonic()
                try:
                    response = await self._await_chat(endpoint, messages, tools, system, req_kwargs, remaining)
                    latency_ms = (time.monotonic() - attempt_start) * 1000
                    breaker.record_success()
                    self._health.get(endpoint.key).record(success=True, latency_ms=latency_ms)
                    info.provider_latency_ms = latency_ms
                    info.total_latency_ms = (time.monotonic() - start) * 1000
                    info.outcome = "success"
                    _log_attempt(info)
                    _safe_notify(self._observer, info)
                    return response
                except DeadlineExceededError:
                    raise
                except Exception as exc:  # noqa: BLE001 - classified below
                    wrapped = exc if isinstance(exc, _LLMError) else to_llm_error(exc, provider=endpoint.provider)
                    latency_ms = (time.monotonic() - attempt_start) * 1000
                    recoverable = is_retryable_error(wrapped)
                    breaker.record_failure(recoverable=recoverable)
                    self._health.get(endpoint.key).record(
                        success=False, latency_ms=latency_ms, category=wrapped.category,
                        timed_out=_is_timeout_type(wrapped), rate_limited=_is_rate_limit_type(wrapped),
                    )
                    info.provider_latency_ms = latency_ms
                    info.retry_reason = f"{type(wrapped).__name__}:{wrapped.category}"
                    last_exc = wrapped
                    if not recoverable:
                        info.outcome = "permanent_error"
                        _log_attempt(info)
                        _safe_notify(self._observer, info)
                        raise wrapped
                    remaining = self._remaining(overall, budget, loop)
                    can_retry_here = attempt < self._policy.retry.max_attempts and (remaining is None or remaining > 0)
                    if can_retry_here:
                        delay = self._backoff_delay(attempt, wrapped)
                        if delay > 0:
                            await asyncio.sleep(delay)
                        _log_attempt(info)
                        continue

                    rem_now = self._remaining(overall, budget, loop)
                    if rem_now is not None and rem_now <= 0:
                        de = DeadlineExceededError(f"{type(wrapped).__name__} after deadline")
                        de.__cause__ = wrapped
                        info.outcome = "deadline"
                        _log_attempt(info)
                        _safe_notify(self._observer, info)
                        raise de

                    if ei < len(endpoints) - 1 and self._policy.fallback.enabled:
                        info.fallback_reason = f"{type(wrapped).__name__}"
                        _log_attempt(info)
                        break
                    info.outcome = "exhausted"
                    _log_attempt(info)
                    _safe_notify(self._observer, info)
                    raise wrapped
        final_exc = last_exc or RuntimeError("async resilience loop exhausted")
        info.outcome = "exhausted"
        _log_attempt(info)
        raise final_exc

    @staticmethod
    def _remaining(overall: float | None, budget: float | None, loop: asyncio.AbstractEventLoop) -> float | None:
        now = loop.time()
        limits = [overall, budget]
        rem = min((l - now for l in limits if l is not None), default=None)
        return rem

    def _request_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        request_t = self._policy.timeout.request
        if request_t is not None and "timeout" not in kwargs:
            return {**kwargs, "timeout": request_t}
        return kwargs

    async def _await_chat(
        self,
        endpoint: Endpoint,
        messages: list[Any],
        tools: list[dict[str, Any]] | None,
        system: str | None,
        kwargs: dict[str, Any],
        remaining: float | None,
    ) -> LLMResponse:
        timeout = remaining
        if timeout is not None:
            return await asyncio.wait_for(endpoint.client.chat(messages, tools, system, **kwargs), timeout)
        return await endpoint.client.chat(messages, tools, system, **kwargs)

    async def chat_stream(  # type: ignore[override]
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        from kinetic_sdk.llm.errors import (
            StreamInterruptedError,
        )

        info = AttemptInfo(provider=self._provider, model=self._model)
        start = time.monotonic()
        endpoints = self._endpoints()
        primary = endpoints[0]
        if not self._breaker(primary.key).allow():
            raise CircuitOpenError(f"circuit open for {primary.key}")
        limiter = await self._limiter(primary.key)
        if not await limiter.acquire():
            raise ConcurrencyLimitError(f"concurrency refused for {primary.key}")
        overall = start + self._policy.timeout.deadline if self._policy.timeout.deadline else None
        budget = start + self._policy.retry.retry_budget if self._policy.retry.retry_budget else None
        idle = self._policy.timeout.stream_idle
        aiter = None
        try:
            endpoint, aiter, first = await _async_stream_to_start(
                endpoints, messages, tools, system, kwargs, info, overall, budget, self._policy, self,
            )
            yield first
            try:
                while True:
                    if idle is not None:
                        try:
                            ev = await asyncio.wait_for(anext(aiter), idle)
                        except StopAsyncIteration:
                            break
                    else:
                        try:
                            ev = await anext(aiter)
                        except StopAsyncIteration:
                            break
                    yield ev
            except asyncio.CancelledError:
                # Cancellation is real — close the provider stream, re-raise.
                close = getattr(aiter, "aclose", None)
                if close is not None:
                    await close()
                raise
            except Exception as exc:  # noqa: BLE001 - mid-stream, no replay
                wrapped = exc if isinstance(exc, _LLMError) else to_llm_error(exc, provider=endpoint.provider)
                self._health.get(endpoint.key).record(
                    success=False, category=wrapped.category,
                    timed_out=_is_timeout_type(wrapped), rate_limited=_is_rate_limit_type(wrapped),
                )
                self._breaker(endpoint.key).record_failure(recoverable=is_retryable_error(wrapped))
                raise StreamInterruptedError(
                    f"stream interrupted on {endpoint.key}: {type(wrapped).__name__}"
                ) from wrapped
            else:
                self._breaker(endpoint.key).record_success()
                self._health.get(endpoint.key).record(success=True)
                info.outcome = "success"
        finally:
            await limiter.release()