"""Trace sampling policies (PR #187).

Sampling decides whether a SPAN is recorded. It is orthogonal to metrics:
operational counters are aggregated from events regardless of trace sampling,
so sampling never drops the request/success/failure counters. Policies are
deterministic where possible (probabilistic sampling keys off the trace id, so
the same trace is sampled the same way across runs; tests can fix ``seed``).
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

from kinetic_sdk.llm.observability.context import ObservabilityContext


class Sampler(ABC):
    @abstractmethod
    def sample(
        self,
        ctx: ObservabilityContext | None,
        *,
        error: bool = False,
        duration_ms: float | None = None,
    ) -> bool:  # pragma: no cover - abstract
        ...


class AlwaysSampler(Sampler):
    def sample(self, ctx=None, *, error=False, duration_ms=None) -> bool:
        return True


class NeverSampler(Sampler):
    def sample(self, ctx=None, *, error=False, duration_ms=None) -> bool:
        return False


class ProbabilisticSampler(Sampler):
    """Sample a deterministic fraction of traces, keyed by trace id.

    Uses SHA-256 of the trace id -> [0,1) so the decision is stable per trace
    (deterministic, testable) and independent of timing/ordering.
    """

    def __init__(self, rate: float = 1.0) -> None:
        if not 0 <= rate <= 1:
            raise ValueError("sampling rate must be within [0, 1]")
        self.rate = rate

    def sample(self, ctx=None, *, error=False, duration_ms=None) -> bool:
        if self.rate >= 1.0:
            return True
        if self.rate <= 0.0:
            return False
        key = (ctx.trace_id if ctx is not None else "") or "no-trace"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        return bucket < self.rate


class ErrorAwareSampler(Sampler):
    """Base policy, PLUS always-on for errored requests (never hide failures)."""

    def __init__(self, base: Sampler) -> None:
        self.base = base

    def sample(self, ctx=None, *, error=False, duration_ms=None) -> bool:
        if error:
            return True
        return self.base.sample(ctx, error=error, duration_ms=duration_ms)


class SlowRequestSampler(Sampler):
    """Base policy, PLUS always-on for slow requests above a threshold."""

    def __init__(self, base: Sampler, slow_ms: float) -> None:
        self.base = base
        self.slow_ms = slow_ms

    def sample(self, ctx=None, *, error=False, duration_ms=None) -> bool:
        if duration_ms is not None and duration_ms >= self.slow_ms:
            return True
        if error:
            return True
        return self.base.sample(ctx, error=error, duration_ms=duration_ms)