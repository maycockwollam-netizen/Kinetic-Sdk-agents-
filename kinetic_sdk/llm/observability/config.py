"""Observability configuration (PR #187)."""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.llm.observability.sampling import AlwaysSampler, Sampler


@dataclass(frozen=True)
class ObservabilityConfig:
    tracer_enabled: bool = True
    metrics_enabled: bool = True
    events_enabled: bool = True
    sampler: Sampler = AlwaysSampler()
    max_metrics: int = 256
    histogram_max_samples: int = 2048
    span_max_kept: int = 512
    #: When set, exporters get a bounded queue of this size (0 = direct).
    exporter_queue_size: int = 1024