"""Metrics engine (PR #187): Counter / Gauge / Histogram, thread-safe.

Histograms keep a BOUNDED reservoir of the most recent samples and derive
percentiles by sorting the current samples. This is a sample-based
approximation (not an exact/exact-P2/T-Digest sketch) — documented; never
claimed as exact. Cardinality is bounded by limiting the NUMBER of metric names
and by refusing high-cardinality label dims (request ids are never labels).
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any

_PERCENTILES = (50, 90, 95, 99)


class MetricError(ValueError):
    """Invalid metric operation / cardinality bound exceeded."""


class Counter:
    __slots__ = ("_value", "_lock")

    def __init__(self) -> None:
        self._value = 0.0
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Gauge:
    __slots__ = ("_value", "_lock")

    def __init__(self) -> None:
        self._value: float | None = None
        self._lock = threading.Lock()

    def set(self, value: float | int) -> None:
        with self._lock:
            self._value = float(value)

    @property
    def value(self) -> float | None:
        with self._lock:
            return self._value


class Histogram:
    """Bounded-reservoir distribution (sample-based percentile approximation)."""

    __slots__ = ("_samples", "_max_samples", "_sum", "_count", "_lock")

    def __init__(self, max_samples: int = 2048) -> None:
        self._samples: deque[float] = deque(maxlen=max_samples)
        self._sum = 0.0
        self._count = 0
        self._lock = threading.Lock()

    def record(self, value: float) -> None:
        with self._lock:
            self._samples.append(value)
            self._sum += value
            self._count += 1

    def _snapshot_values(self) -> list[float]:
        with self._lock:
            return sorted(self._samples)

    def percentile(self, p: int) -> float | None:
        values = self._snapshot_values()
        if not values:
            return None
        if p <= 0:
            return values[0]
        if p >= 100:
            return values[-1]
        idx = (len(values) - 1) * p / 100.0
        lower = values[int(math.floor(idx))]
        upper = values[int(math.ceil(idx))]
        frac = idx - math.floor(idx)
        return lower + (upper - lower) * frac

    def summary(self) -> dict[str, Any]:
        with self._lock:
            values = sorted(self._samples)
            count = self._count
            total = self._sum
            mean = total / count if count else None
            out: dict[str, Any] = {
                "count": count,
                "sum": total,
                "mean": mean,
                "min": values[0] if values else None,
                "max": values[-1] if values else None,
            }
        for p in _PERCENTILES:
            out[f"p{p}"] = self.percentile(p)
        return out


class MetricRegistry:
    """Thread-safe registry of named metrics with a hard bound on names."""

    def __init__(self, max_metrics: int = 256) -> None:
        self._max = max_metrics
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}

    def _allocates(self, name: str) -> bool:
        existing = (
            name in self._counters or name in self._gauges or name in self._histograms
        )
        if existing:
            return True
        total = len(self._counters) + len(self._gauges) + len(self._histograms)
        return total < self._max

    def counter(self, name: str) -> Counter:
        with self._lock:
            if name not in self._counters:
                if not self._allocates(name):
                    raise MetricError(f"metric cardinality bound exceeded ({self._max})")
                self._counters[name] = Counter()
            return self._counters[name]

    def gauge(self, name: str) -> Gauge:
        with self._lock:
            if name not in self._gauges:
                if not self._allocates(name):
                    raise MetricError(f"metric cardinality bound exceeded ({self._max})")
                self._gauges[name] = Gauge()
            return self._gauges[name]

    def histogram(self, name: str) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                if not self._allocates(name):
                    raise MetricError(f"metric cardinality bound exceeded ({self._max})")
                self._histograms[name] = Histogram()
            return self._histograms[name]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = {k: v.value for k, v in self._counters.items()}
            gauges = {k: v.value for k, v in self._gauges.items()}
            histograms = {k: v.summary() for k, v in self._histograms.items()}
        return {"counters": counters, "gauges": gauges, "histograms": histograms}

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()