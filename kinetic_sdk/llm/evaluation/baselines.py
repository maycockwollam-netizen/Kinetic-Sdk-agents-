"""Baseline management (PR #187).

A :class:`Baseline` captures the provenance of a reference evaluation run so it
can be compared to future runs. Baselines are NOT auto-promoted by a new run —
promotion is explicit (``replace=True``) and validated.
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from kinetic_sdk.llm.evaluation.reports import EvaluationReport


class BaselineError(ValueError):
    """Invalid baseline / store conflict / missing baseline."""


@dataclass(frozen=True)
class Baseline:
    name: str
    dataset_version: int
    evaluator_versions: Mapping[str, str]
    metrics: Mapping[str, Any]  # curated numbers from the report
    model: str | None = None
    provider: str | None = None
    routing_policy: str | None = None
    sdk_version: str | None = None
    created_at: str = ""

    @classmethod
    def from_report(cls, name: str, report: EvaluationReport) -> "Baseline":
        return cls(
            name=name,
            dataset_version=report.dataset_version,
            evaluator_versions={k: str(v) for k, v in report.evaluator_versions.items()},
            metrics={
                "pass_rate": report.pass_rate,
                "overall_score": report.overall_score,
                "per_evaluator": {k: dict(v) for k, v in report.per_evaluator.items()},
                "latency": dict(report.latency_summary),
                "cost": dict(report.cost_summary),
            },
            model=report.model, provider=report.provider,
            routing_policy=report.routing_policy, sdk_version=report.sdk_version,
            created_at=report.created_at or datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaselineStore(ABC):
    @abstractmethod
    def save(self, baseline: Baseline, *, replace: bool = False) -> Baseline: ...

    @abstractmethod
    def get(self, name: str) -> Baseline: ...

    @abstractmethod
    def list(self) -> list[str]: ...


class InMemoryBaselineStore(BaselineStore):
    def __init__(self) -> None:
        self._store: dict[str, Baseline] = {}
        self._lock = threading.Lock()

    def save(self, baseline: Baseline, *, replace: bool = False) -> Baseline:
        with self._lock:
            if baseline.name in self._store and not replace:
                raise BaselineError(f"baseline {baseline.name!r} exists; promote explicitly (replace=True)")
            self._store[baseline.name] = baseline
        return baseline

    def get(self, name: str) -> Baseline:
        with self._lock:
            baseline = self._store.get(name)
        if baseline is None:
            raise BaselineError(f"unknown baseline {name!r}")
        return baseline

    def list(self) -> list[str]:
        with self._lock:
            return sorted(self._store)


class JsonFileBaselineStore(BaselineStore):
    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._store: dict[str, dict[str, Any]] = {}
        if self._path.exists():
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if raw.get("schema_version") != self.SCHEMA_VERSION:
                raise BaselineError("baseline store schema mismatch")
            self._store = raw.get("baselines", {})

    def save(self, baseline: Baseline, *, replace: bool = False) -> Baseline:
        with self._lock:
            if baseline.name in self._store and not replace:
                raise BaselineError(f"baseline {baseline.name!r} exists; promote explicitly (replace=True)")
            self._store[baseline.name] = baseline.to_dict()
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(json.dumps({"schema_version": self.SCHEMA_VERSION,
                                       "baselines": self._store}, sort_keys=True), encoding="utf-8")
            tmp.replace(self._path)
        return baseline

    def get(self, name: str) -> Baseline:
        with self._lock:
            data = self._store.get(name)
        if data is None:
            raise BaselineError(f"unknown baseline {name!r}")
        return _baseline_from_dict(name, data)

    def list(self) -> list[str]:
        with self._lock:
            return sorted(self._store)


def _baseline_from_dict(name: str, data: dict[str, Any]) -> Baseline:
    return Baseline(
        name=name, dataset_version=int(data.get("dataset_version", 0)),
        evaluator_versions=dict(data.get("evaluator_versions", {})),
        metrics=data.get("metrics", {}), model=data.get("model"),
        provider=data.get("provider"), routing_policy=data.get("routing_policy"),
        sdk_version=data.get("sdk_version"), created_at=data.get("created_at", ""),
    )