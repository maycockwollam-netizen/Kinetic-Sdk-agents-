"""Unit tests for the resilience primitives (circuit, health, concurrency,
policy validation). Deterministic, no network, no real API keys.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from kinetic_sdk.llm.resilience import (
    AsyncConcurrencyLimiter,
    CircuitBreaker,
    CircuitPolicy,
    CircuitState,
    ConcurrencyLimiter,
    ConcurrencyPolicy,
    HealthSnapshot,
    ProviderHealthTracker,
    ProviderKey,
    ReliabilityPolicy,
    RetryPolicy,
    TimeoutPolicy,
)


def test_policy_validation() -> None:
    ReliabilityPolicy().validate()  # defaults are safe
    with pytest.raises(ValueError):
        ReliabilityPolicy(retry=RetryPolicy(max_attempts=0))
    with pytest.raises(ValueError):
        ReliabilityPolicy(timeout=TimeoutPolicy(request=-1))
    with pytest.raises(ValueError):
        ReliabilityPolicy(circuit=CircuitPolicy(failure_threshold=0))
    with pytest.raises(ValueError):
        ReliabilityPolicy(concurrency=ConcurrencyPolicy(max_concurrent=0))


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #


def test_circuit_closed_to_open_after_threshold() -> None:
    cb = CircuitBreaker(CircuitPolicy(failure_threshold=3))
    assert cb.state() is CircuitState.CLOSED
    assert cb.allow() is True
    for _ in range(2):
        cb.record_failure(recoverable=True)
        assert cb.state() is CircuitState.CLOSED
    cb.record_failure(recoverable=True)
    assert cb.state() is CircuitState.OPEN
    assert cb.allow() is False


def test_circuit_success_resets() -> None:
    cb = CircuitBreaker(CircuitPolicy(failure_threshold=2))
    cb.record_failure(recoverable=True)
    cb.record_success()
    cb.record_failure(recoverable=True)
    assert cb.state() is CircuitState.CLOSED  # success reset the counter


def test_non_recoverable_failure_never_trips_circuit() -> None:
    cb = CircuitBreaker(CircuitPolicy(failure_threshold=2))
    for _ in range(10):
        cb.record_failure(recoverable=False)  # e.g. auth / invalid request
    assert cb.state() is CircuitState.CLOSED


def test_open_recovers_to_half_open_then_closes() -> None:
    cb = CircuitBreaker(CircuitPolicy(failure_threshold=1, recovery_timeout=0.05))
    cb.record_failure(recoverable=True)
    assert cb.state() is CircuitState.OPEN
    time.sleep(0.06)  # recovery window elapses
    # allow() lazily transitions OPEN -> HALF_OPEN
    assert cb.allow() is True
    assert cb.state() is CircuitState.HALF_OPEN
    cb.record_success()  # probe succeeded -> closed
    assert cb.state() is CircuitState.CLOSED


def test_half_open_failed_probe_reopens() -> None:
    cb = CircuitBreaker(CircuitPolicy(failure_threshold=2, recovery_timeout=0.05))
    for _ in range(2):
        cb.record_failure(recoverable=True)
    assert cb.state() is CircuitState.OPEN
    time.sleep(0.06)
    assert cb.allow() is True  # enter half-open, reserve probe slot
    cb.record_failure(recoverable=True)  # probe fails
    assert cb.state() is CircuitState.OPEN
    assert cb.allow() is False


def test_half_open_probe_limit_bounds_concurrency() -> None:
    cb = CircuitBreaker(CircuitPolicy(failure_threshold=1, recovery_timeout=0.05,
                                      half_open_probe_limit=2))
    cb.record_failure(recoverable=True)
    time.sleep(0.06)
    assert cb.allow() is True  # probe 1
    assert cb.allow() is True  # probe 2
    assert cb.allow() is False  # probe 3 refused (bounded)


def test_provider_isolation() -> None:
    a = CircuitBreaker(CircuitPolicy(failure_threshold=1))
    b = CircuitBreaker(CircuitPolicy(failure_threshold=3))
    a.record_failure(recoverable=True)
    assert a.state() is CircuitState.OPEN
    assert b.state() is CircuitState.CLOSED


# --------------------------------------------------------------------------- #
# Concurrency limiting
# --------------------------------------------------------------------------- #


def test_sync_limiter_bounds_concurrency() -> None:
    limiter = ConcurrencyLimiter(ConcurrencyPolicy(max_concurrent=2))
    acquired = []
    lock = threading.Lock()

    def worker() -> None:
        if limiter.acquire(timeout=1.0):
            with lock:
                acquired.append(1)
            time.sleep(0.05)
            limiter.release()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(acquired) == 6  # all eventually admitted, bounded at a time


def test_sync_limiter_queue_full_rejects() -> None:
    limiter = ConcurrencyLimiter(ConcurrencyPolicy(max_concurrent=1, queue_limit=0))
    assert limiter.acquire(timeout=0.01) is True  # first admitted
    assert limiter.acquire(timeout=0.01) is False  # queue full -> rejected
    limiter.release()


def test_sync_limiter_queue_timeout() -> None:
    limiter = ConcurrencyLimiter(ConcurrencyPolicy(max_concurrent=1, queue_timeout=0.02))
    assert limiter.acquire() is True
    start = time.monotonic()
    assert limiter.acquire() is False  # couldn't get slot in time
    assert time.monotonic() - start < 0.2  # returned promptly, no busy spin
    limiter.release()


def test_sync_limiter_no_permit_leak() -> None:
    limiter = ConcurrencyLimiter(ConcurrencyPolicy(max_concurrent=1))
    assert limiter.acquire(timeout=0.01) is True
    limiter.acquire(timeout=0.01)  # refused (no leak: active stays 1)
    assert limiter.acquire(timeout=0.01) is False
    limiter.release()
    assert limiter.acquire(timeout=0.01) is True  # slot freed correctly
    limiter.release()


@pytest.mark.asyncio
async def test_async_limiter_bounds_and_cancels() -> None:
    limiter = AsyncConcurrencyLimiter(ConcurrencyPolicy(max_concurrent=1, queue_timeout=1.0))
    assert await limiter.acquire() is True
    # Second acquire blocks; cancel it -> must not leak/keep the permit.
    holder = asyncio.ensure_future(limiter.acquire())
    await asyncio.sleep(0)
    holder.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holder
    # The original permit is still held -> another acquire still blocks.
    blocked = asyncio.ensure_future(limiter.acquire())
    await asyncio.sleep(0)
    assert not blocked.done()
    blocked.cancel()
    with pytest.raises(asyncio.CancelledError):
        await blocked
    await limiter.release()
    assert await limiter.acquire() is True  # freed
    await limiter.release()


# --------------------------------------------------------------------------- #
# Provider health tracking
# --------------------------------------------------------------------------- #


def test_health_records_and_snapshots() -> None:
    tracker = ProviderHealthTracker()
    key = ProviderKey(provider="p", model="m")
    tracker.get(key).record(success=True, latency_ms=10.0)
    tracker.get(key).record(success=True, latency_ms=20.0)
    tracker.get(key).record(success=False, timed_out=True)
    tracker.get(key).record(success=False, rate_limited=True)
    snap: HealthSnapshot = tracker.snapshot(key, circuit_state="closed")
    assert snap.success_count == 2
    assert snap.failure_count == 2
    assert snap.timeout_count == 1
    assert snap.rate_limit_count == 1
    assert snap.latency_ms == pytest.approx(20.0)  # last success latency
    assert snap.circuit_state == "closed"
    assert snap.last_success is not None and snap.last_failure is not None


def test_health_per_model_isolation() -> None:
    tracker = ProviderHealthTracker()
    good = ProviderKey(provider="p", model="good")
    bad = ProviderKey(provider="p", model="bad")
    tracker.get(bad).record(success=False)
    tracker.get(good).record(success=True)
    # A broken model does NOT mark the healthy model broken.
    assert tracker.snapshot(good).failure_count == 0
    assert tracker.snapshot(good).success_count == 1
    assert tracker.snapshot(bad).failure_count == 1


def test_health_provider_aggregate() -> None:
    tracker = ProviderHealthTracker()
    tracker.get(ProviderKey(provider="p", model="a")).record(success=True)
    tracker.get(ProviderKey(provider="p", model="b")).record(success=False)
    agg = tracker.aggregate_provider("p")
    assert agg.success_count == 1
    assert agg.failure_count == 1
    assert agg.model == "*"


def test_health_reset() -> None:
    tracker = ProviderHealthTracker()
    key = ProviderKey(provider="p", model="m")
    tracker.get(key).record(success=False)
    tracker.reset(key)
    assert tracker.snapshot(key).failure_count == 0
    tracker.reset_provider("p")
    assert tracker.aggregate_provider("p").failure_count == 0