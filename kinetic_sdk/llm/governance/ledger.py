"""Usage ledger (Governance Engine, PR #186).

An append-only, idempotent accounting store. Records are immutable — a mistake
is corrected with a new :class:`UsageLedgerEntry` referencing the original
(``correction_of``), never by editing history. Duplicate completion of the same
``(request_id, attempt_id)`` is detected and returns the existing entry (no
double-cost). Storage is a small in-memory or JSON-file backend (atomic write +
schema version); no distributed database in this PR.
"""

from __future__ import annotations

import json
import threading
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from kinetic_sdk.llm.governance.usage import UsageRecord

SCHEMA_VERSION = 1


class LedgerError(RuntimeError):
    """Storage / consistency failure. Never silently merged."""


@dataclass(frozen=True)
class UsageLedgerEntry:
    """One immutable accounting record (never contains prompt/secrets)."""

    event_id: str
    request_id: str
    provider: str
    model: str
    project_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None
    tenant_id: str | None = None
    execution_status: str = "completed"  # completed|failed|stream_interrupted|cancelled|timeout
    estimated_cost: str | None = None  # serialised Money string
    actual_cost: str | None = None
    currency: str = "USD"
    pricing_version: str | None = None
    attempt_id: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    usage: UsageRecord | None = None
    correction_of: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "request_id": self.request_id,
            "attempt_id": self.attempt_id,
            "provider": self.provider,
            "model": self.model,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "tenant_id": self.tenant_id,
            "execution_status": self.execution_status,
            "estimated_cost": self.estimated_cost,
            "actual_cost": self.actual_cost,
            "currency": self.currency,
            "pricing_version": self.pricing_version,
            "timestamp": self.timestamp,
            "usage": self.usage.to_dict() if self.usage is not None else None,
            "correction_of": self.correction_of,
        }


class UsageLedger(ABC):
    """Append-only, idempotent usage store."""

    @abstractmethod
    def commit(self, entry: "UsageLedgerEntry") -> "UsageLedgerEntry":
        """Record *entry* idempotently; duplicate (request_id, attempt_id) is a no-op."""

    @abstractmethod
    def get(self, event_id: str) -> "UsageLedgerEntry | None":
        ...

    @abstractmethod
    def entries(self) -> list[UsageLedgerEntry]:
        ...

    def contains(self, request_id: str, attempt_id: str | None) -> bool:
        """Whether this (logical request, attempt) already has a settling entry.

        The engine uses this for idempotency BEFORE any budget/quota accounting,
        so a concurrent duplicate completion can never double-record cost.
        """
        return self.get_by_attempt(request_id, attempt_id) is not None

    def get_by_attempt(self, request_id: str, attempt_id: str | None) -> "UsageLedgerEntry | None":
        """Return the settling entry for a (request, attempt), or ``None``."""
        return None

    @abstractmethod
    def close(self) -> None:
        ...


class InMemoryUsageLedger(UsageLedger):
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_event: dict[str, UsageLedgerEntry] = {}
        self._by_attempt: dict[tuple[str, str], UsageLedgerEntry] = {}  # (request_id, attempt_id)

    def commit(self, entry: UsageLedgerEntry) -> UsageLedgerEntry:
        with self._lock:
            key = (entry.request_id, entry.attempt_id or "")
            existing = self._by_attempt.get(key)
            if existing is not None:
                return existing  # idempotent
            if entry.correction_of and entry.correction_of not in self._by_event:
                raise LedgerError(f"correction references unknown event {entry.correction_of!r}")
            self._by_event[entry.event_id] = entry
            # Do not index corrections as the canonical attempt record.
            if not entry.correction_of:
                self._by_attempt[key] = entry
            return entry

    def get(self, event_id: str) -> UsageLedgerEntry | None:
        with self._lock:
            return self._by_event.get(event_id)

    def get_by_attempt(self, request_id: str, attempt_id: str | None) -> UsageLedgerEntry | None:
        with self._lock:
            return self._by_attempt.get((request_id, attempt_id or ""))

    def entries(self) -> list[UsageLedgerEntry]:
        with self._lock:
            return list(self._by_event.values())

    def close(self) -> None:
        pass


class JsonFileUsageLedger(UsageLedger):
    """Atomic JSON-file ledger (tmp + rename, schema-versioned, thread-safe)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "entries": []}
        self._by_event: dict[str, UsageLedgerEntry] = {}
        self._by_attempt: dict[tuple[str, str], UsageLedgerEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LedgerError(f"ledger file {self._path} is corrupt: {exc}") from exc
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise LedgerError(
                f"ledger schema mismatch: found {raw.get('schema_version')}, expected {SCHEMA_VERSION}"
            )
        for item in raw.get("entries", []):
            entry = _entry_from_dict(item)
            self._by_event[entry.event_id] = entry
            if not entry.correction_of:
                self._by_attempt[(entry.request_id, entry.attempt_id or "")] = entry

    def _flush(self) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "entries": [e.to_dict() for e in self._by_event.values()],
        }
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        tmp.replace(self._path)

    def commit(self, entry: UsageLedgerEntry) -> UsageLedgerEntry:
        with self._lock:
            existing = self._by_attempt.get((entry.request_id, entry.attempt_id or ""))
            if existing is not None:
                return existing
            if entry.correction_of and entry.correction_of not in self._by_event:
                raise LedgerError(f"correction references unknown event {entry.correction_of!r}")
            self._by_event[entry.event_id] = entry
            if not entry.correction_of:
                self._by_attempt[(entry.request_id, entry.attempt_id or "")] = entry
            self._flush()
            return entry

    def get(self, event_id: str) -> UsageLedgerEntry | None:
        with self._lock:
            return self._by_event.get(event_id)

    def get_by_attempt(self, request_id: str, attempt_id: str | None) -> UsageLedgerEntry | None:
        with self._lock:
            return self._by_attempt.get((request_id, attempt_id or ""))

    def entries(self) -> list[UsageLedgerEntry]:
        with self._lock:
            return list(self._by_event.values())

    def close(self) -> None:
        pass


def _entry_from_dict(item: Mapping[str, Any]) -> UsageLedgerEntry:
    raw_usage = item.get("usage")
    usage = (
        UsageRecord(
            source=UsageSourceCompat(raw_usage.get("source", "unknown")),
            input_tokens=raw_usage.get("input_tokens"),
            output_tokens=raw_usage.get("output_tokens"),
            cached_input_tokens=raw_usage.get("cached_input_tokens"),
            reasoning_tokens=raw_usage.get("reasoning_tokens"),
            audio_tokens=raw_usage.get("audio_tokens"),
        )
        if raw_usage else None
    )
    return UsageLedgerEntry(**{**item, "usage": usage})


from kinetic_sdk.llm.governance.usage import UsageSource as UsageSourceCompat  # noqa: E402


def new_event_id() -> str:
    return uuid.uuid4().hex