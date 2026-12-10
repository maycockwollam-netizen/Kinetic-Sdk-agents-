"""Usage quota management (Governance Engine, PR #186).

Distinct from budget (spending): quota bounds USE — requests and tokens per
window and concurrent in-flight. Enforcement is deterministic and thread-safe;
counters reset on the window boundary; a logical request is counted ONCE even
if the execution retries (retries do NOT double-count the request).
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from kinetic_sdk.llm.governance.usage import UsageRecord


class QuotaError(ValueError):
    """Invalid quota definition."""


class QuotaExceededError(QuotaError):
    """A quota window was full."""


@dataclass(frozen=True)
class QuotaLimit:
    key: str  # e.g. "global" | "provider:openai" | "model:gpt-4o" | "project:x"
    requests_per_minute: int | None = None
    requests_per_hour: int | None = None
    requests_per_day: int | None = None
    tokens_per_minute: int | None = None
    tokens_per_hour: int | None = None
    tokens_per_day: int | None = None
    max_concurrent: int | None = None

    def __post_init__(self) -> None:
        if not self.key:
            raise QuotaError("quota requires a key")
        if not any((self.requests_per_minute, self.requests_per_hour, self.requests_per_day,
                    self.tokens_per_minute, self.tokens_per_hour, self.tokens_per_day,
                    self.max_concurrent)):
            raise QuotaError(f"quota {self.key!r} has no constraints")


@dataclass
class _WindowBucket:
    key: str
    window_seconds: int
    count: int = 0
    tokens: int = 0
    started_at: float = field(default_factory=time.monotonic)

    def reset_if_expired(self, now: float) -> None:
        if int((now - self.started_at) // self.window_seconds) >= 1:
            self.count = 0
            self.tokens = 0
            self.started_at = now


@dataclass
class QuotaDecision:
    allowed: bool
    key: str
    reason: str = ""
    concurrent_grant: str | None = None


class QuotaManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._limits: dict[str, QuotaLimit] = {}
        self._buckets: dict[tuple[str, int], _WindowBucket] = {}
        self._concurrent: dict[str, int] = {}
        self._grants: dict[str, str] = {}  # grant_id -> key
        self._now: Callable[[], float] = time.monotonic

    def set_clock(self, clock: Callable[[], float]) -> None:
        self._now = clock

    def set_limit(self, limit: QuotaLimit, *, replace: bool = False) -> None:
        with self._lock:
            if limit.key in self._limits and not replace:
                raise QuotaError(f"quota {limit.key!r} already set")
            self._limits[limit.key] = limit

    def has_limit(self, key: str) -> bool:
        return key in self._limits

    def _bucket(self, key: str, window_seconds: int) -> _WindowBucket:
        bucket = self._buckets.get((key, window_seconds))
        if bucket is None:
            now = self._now()
            bucket = _WindowBucket(key=key, window_seconds=window_seconds, started_at=now)
            self._buckets[(key, window_seconds)] = bucket
        bucket.reset_if_expired(self._now())
        return bucket

    def checks_allowed(self, limit: QuotaLimit, *, extra_tokens: int) -> str | None:
        for attr, window in (("requests_per_minute", 60), ("requests_per_hour", 3600),
                             ("requests_per_day", 86400)):
            cap = getattr(limit, attr)
            if cap is None:
                continue
            bucket = self._bucket(limit.key, window)
            if bucket.count + 1 > cap:
                return f"quota {limit.key} requests per {window}s exceeded ({cap})"
        for attr, window in (("tokens_per_minute", 60), ("tokens_per_hour", 3600),
                             ("tokens_per_day", 86400)):
            cap = getattr(limit, attr)
            if cap is None:
                continue
            bucket = self._bucket(limit.key, window)
            if bucket.tokens + extra_tokens > cap:
                return f"quota {limit.key} tokens per {window}s exceeded ({cap})"
        return None

    def authorize_request(self, key: str, *, estimated_tokens: int = 0) -> QuotaDecision:
        """Count one logical request (once, even across retries) against *key*."""
        now = self._now()
        with self._lock:
            limit = self._limits.get(key)
            if limit is None:
                return QuotaDecision(True, key, "no quota configured")
            # Enforce token windows against the pre-flight ESTIMATE too.
            reason = self.checks_allowed(limit, extra_tokens=estimated_tokens)
            if reason is not None:
                return QuotaDecision(False, key, reason)

            # Concurrency admission (if a concurrent cap is set).
            if limit.max_concurrent is not None:
                active = self._concurrent.get(key, 0)
                if active >= limit.max_concurrent:
                    return QuotaDecision(False, key,
                        f"quota {key} concurrent limit reached ({limit.max_concurrent})")
                grant = uuid.uuid4().hex
                self._concurrent[key] = active + 1
                self._grants[grant] = key
                self._bump_requests(limit, now)
                return QuotaDecision(True, key, "", concurrent_grant=grant)

            self._bump_requests(limit, now)
            return QuotaDecision(True, key, "")

    def _bump_requests(self, limit: QuotaLimit, now: float) -> None:
        for window in (60, 3600, 86400):
            if getattr(limit, {60: "requests_per_minute", 3600: "requests_per_hour",
                              86400: "requests_per_day"}[window]) is not None:
                self._bucket(limit.key, window).count += 1

    def record_tokens(self, key: str, usage: UsageRecord) -> None:
        """Add ACTUAL token consumption to token windows (once per logical request)."""
        with self._lock:
            limit = self._limits.get(key)
            if limit is None:
                return
            tokens = (usage.total_tokens or 0)
            if tokens <= 0:
                return
            for window in (60, 3600, 86400):
                attr = {60: "tokens_per_minute", 3600: "tokens_per_hour",
                        86400: "tokens_per_day"}.get(window)
                if attr is not None and getattr(limit, attr) is not None:
                    self._bucket(key, window).tokens += tokens

    def release_concurrent(self, grant: str) -> None:
        with self._lock:
            key = self._grants.pop(grant, None)
            if key is None:
                return
            self._concurrent[key] = max(0, self._concurrent.get(key, 1) - 1)

    def snapshot(self, key: str) -> dict[str, int]:
        with self._lock:
            out: dict[str, int] = {"concurrent": self._concurrent.get(key, 0)}
            for (k, window), bucket in self._buckets.items():
                if k == key:
                    out[f"requests_{window}s"] = bucket.count
                    out[f"tokens_{window}s"] = bucket.tokens
            return out