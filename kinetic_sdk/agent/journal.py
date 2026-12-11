"""Durable execution journal (M4).

The journal is the durable, append-only record of *orchestration intent and
outcome* — distinct from three cousins the audit explicitly separates:

* **Replay** (``replay/``) records every emitted event for playback;
* **Conversation store** (``conversation/``) records the message history;
* **Audit log** (``security/audit.py``) records permission/security events.

The journal records lifecycle markers an operator needs for recovery and
post-mortem: ``task.created``, ``task.plan_created``, ``step.started``,
``tool.requested``, ``tool.completed``, ``step.completed``,
``approval.requested``, ``recovery.started``, ``task.completed``, etc. It is
schema-versioned, sequence-ordered, correlation-tagged and redacted before
persistence (credentials and raw prompts never reach the journal).

Runtime-agnostic: pure Python, no ``asyncio``/``threading``. Persistence is
behind the :class:`ExecutionJournal` ABC so hosts can mount their own store.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from kinetic_sdk.security.redact import redact_value

__all__ = [
    "JOURNAL_SCHEMA_VERSION",
    "ExecutionJournal",
    "InMemoryJournal",
    "JournalEntry",
    "JournalKind",
    "JournalRecorder",
    "JsonFileJournal",
    "JournalStoreError",
    "validate_entry",
]

JOURNAL_SCHEMA_VERSION = 1

#: Marker kinds an operator can rely on for recovery decisions.
TASK_LIFECYCLE_KINDS = frozenset(
    {
        "task.created",
        "task.plan_created",
        "task.completed",
        "task.failed",
        "task.cancelled",
        "recovery.started",
    }
)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JournalKind(str, Enum):
    """Fixed, stable journal event kinds."""

    TASK_CREATED = "task.created"
    TASK_PLAN_CREATED = "task.plan_created"
    STEP_STARTED = "step.started"
    STEP_COMPLETED = "step.completed"
    STEP_FAILED = "step.failed"
    TOOL_REQUESTED = "tool.requested"
    TOOL_COMPLETED = "tool.completed"
    TOOL_FAILED = "tool.failed"
    APPROVAL_REQUESTED = "approval.requested"
    RECOVERY_STARTED = "recovery.started"
    TASK_COMPLETED = "task.completed"
    TASK_FAILED = "task.failed"
    TASK_CANCELLED = "task.cancelled"


@dataclass(frozen=True)
class JournalEntry:
    """One immutable journal record.

    Attributes:
        sequence: Monotonic per-journal index, starting at 0 and contiguous.
        timestamp: ISO-8601 UTC instant.
        kind: One of :class:`JournalKind`.
        correlation_id: Cross-module correlation id (defaults to task_id).
        task_id: Owning task id (``None`` = no task context).
        step_id: Owning step id (``None`` = not step-scoped).
        attempt_id: Owning attempt id (``None`` for first-attempt records).
        tool_execution_id: Owning tool execution id.
        payload: Redacted JSON-like payload (never credentials/raw prompts).
    """

    sequence: int
    timestamp: str
    kind: JournalKind
    correlation_id: str = ""
    task_id: str | None = None
    step_id: str | None = None
    attempt_id: str | None = None
    tool_execution_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": JOURNAL_SCHEMA_VERSION,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "kind": self.kind.value,
            "correlation_id": self.correlation_id,
            "payload": dict(self.payload),
        }
        for key in ("task_id", "step_id", "attempt_id", "tool_execution_id"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JournalEntry":
        problems = validate_entry(data)
        if problems:
            raise ValueError("invalid journal entry: " + "; ".join(problems))
        return cls(
            sequence=int(data["sequence"]),
            timestamp=str(data["timestamp"]),
            kind=JournalKind(str(data["kind"])),
            correlation_id=str(data.get("correlation_id", "")),
            task_id=data.get("task_id"),
            step_id=data.get("step_id"),
            attempt_id=data.get("attempt_id"),
            tool_execution_id=data.get("tool_execution_id"),
            payload=dict(data.get("payload", {})),
        )


def validate_entry(data: dict[str, Any]) -> list[str]:
    """Structural validation for one deserialised journal record."""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["entry must be a dict"]
    if data.get("schema_version") != JOURNAL_SCHEMA_VERSION:
        problems.append(
            f"schema_version must be {JOURNAL_SCHEMA_VERSION}, got "
            f"{data.get('schema_version')!r}"
        )
    if not isinstance(data.get("sequence"), int) or data["sequence"] < 0:
        problems.append("sequence must be a non-negative int")
    if not isinstance(data.get("timestamp"), str) or not data["timestamp"]:
        problems.append("timestamp must be a non-empty string")
    try:
        JournalKind(str(data.get("kind")))
    except ValueError:
        problems.append(f"unknown journal kind {data.get('kind')!r}")
    if not isinstance(data.get("correlation_id"), str):
        problems.append("correlation_id must be a string")
    for key in ("task_id", "step_id", "attempt_id", "tool_execution_id"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            problems.append(f"{key} must be a non-empty string when supplied")
    if not isinstance(data.get("payload", {}), dict):
        problems.append("payload must be a dict")
    return problems


class ExecutionJournal(ABC):
    """Append-only journal interface.

    Implementations must:
    * assign strictly increasing contiguous ``sequence`` values;
    * persist every append (no buffering without flush on demand);
    * refuse to load/corrupt data (raise :class:`JournalStoreError`).
    """

    @abstractmethod
    def append(self, entry: JournalEntry) -> int:
        """Persist *entry* (its ``sequence`` is overwritten with the next id)
        and return the assigned sequence."""

    @abstractmethod
    def entries(self) -> tuple[JournalEntry, ...]:
        """All entries in sequence order."""

    @abstractmethod
    def clear(self) -> None:
        """Drop all entries."""


class JournalStoreError(RuntimeError):
    """A journal could not be read/written safely."""


class InMemoryJournal(ExecutionJournal):
    """Append-only journal kept in memory (tests / ephemeral runs)."""

    def __init__(self) -> None:
        self._entries: list[JournalEntry] = []

    def append(self, entry: JournalEntry) -> int:
        sequence = len(self._entries)
        stamped = JournalEntry(
            sequence=sequence,
            timestamp=entry.timestamp,
            kind=entry.kind,
            correlation_id=entry.correlation_id,
            task_id=entry.task_id,
            step_id=entry.step_id,
            attempt_id=entry.attempt_id,
            tool_execution_id=entry.tool_execution_id,
            payload=dict(entry.payload),
        )
        self._entries.append(stamped)
        return sequence

    def entries(self) -> tuple[JournalEntry, ...]:
        return tuple(self._entries)

    def clear(self) -> None:
        self._entries.clear()


class JsonFileJournal(ExecutionJournal):
    """JSON-lines journal (one record per line, atomically flushed).

    Each append writes a single JSON line and fsyncs the file, then the index
    is rebuilt by parsing the whole file on load. A trailing partial line
    (crash mid-write) is ignored on load — the durable prefix is valid.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, entry: JournalEntry) -> int:
        sequence = len(self.entries())
        stamped = JournalEntry(
            sequence=sequence,
            timestamp=entry.timestamp,
            kind=entry.kind,
            correlation_id=entry.correlation_id,
            task_id=entry.task_id,
            step_id=entry.step_id,
            attempt_id=entry.attempt_id,
            tool_execution_id=entry.tool_execution_id,
            payload=dict(entry.payload),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(stamped.to_dict(), ensure_ascii=False, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return sequence

    def entries(self) -> tuple[JournalEntry, ...]:
        if not self.path.exists():
            return ()
        result: list[JournalEntry] = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partial trailing line from a crash; ignore
                try:
                    result.append(JournalEntry.from_dict(raw))
                except (TypeError, ValueError, KeyError) as exc:
                    raise JournalStoreError(
                        f"corrupt journal line in {self.path}: {exc}"
                    ) from exc
        # Enforce sequence contiguity (and heal indexes written out of order).
        for index, entry in enumerate(result):
            if entry.sequence != index:
                raise JournalStoreError(
                    f"journal sequence gap/corruption at index {index} "
                    f"(found {entry.sequence}) in {self.path}"
                )
        return tuple(result)

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


@dataclass(frozen=True)
class JournalRecorder:
    """Thin recorder bound to one journal + correlation context.

    Provides the named lifecycle markers and guarantees every payload is
    redacted before persistence and every entry gets the correlation ids.
    """

    journal: ExecutionJournal
    correlation_id: str = ""
    task_id: str | None = None

    def _record(
        self,
        kind: JournalKind,
        *,
        step_id: str | None = None,
        attempt_id: str | None = None,
        tool_execution_id: str | None = None,
        payload: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> JournalEntry:
        entry = JournalEntry(
            sequence=0,  # overwritten by journal.append
            timestamp=timestamp or _utcnow_iso(),
            kind=kind,
            correlation_id=self.correlation_id or self.task_id or "",
            task_id=self.task_id,
            step_id=step_id,
            attempt_id=attempt_id,
            tool_execution_id=tool_execution_id,
            payload=redact_value(payload or {}),
        )
        self.journal.append(entry)
        return entry

    def task_created(self, goal: str, **extra: Any) -> JournalEntry:
        return self._record(JournalKind.TASK_CREATED, payload={"goal": goal, **extra})

    def task_plan_created(self, revision: int, steps: list[str], **extra: Any) -> JournalEntry:
        return self._record(
            JournalKind.TASK_PLAN_CREATED,
            payload={"revision": revision, "steps": steps, **extra},
        )

    def step_started(self, step_id: str, title: str) -> JournalEntry:
        return self._record(
            JournalKind.STEP_STARTED, step_id=step_id, payload={"title": title}
        )

    def step_completed(self, step_id: str) -> JournalEntry:
        return self._record(JournalKind.STEP_COMPLETED, step_id=step_id)

    def step_failed(self, step_id: str, error: str | None = None) -> JournalEntry:
        return self._record(
            JournalKind.STEP_FAILED, step_id=step_id, payload={"error": error}
        )

    def tool_requested(
        self,
        tool: str,
        *,
        step_id: str | None = None,
        attempt_id: str | None = None,
        tool_execution_id: str | None = None,
    ) -> JournalEntry:
        return self._record(
            JournalKind.TOOL_REQUESTED,
            step_id=step_id,
            attempt_id=attempt_id,
            tool_execution_id=tool_execution_id,
            payload={"tool": tool},
        )

    def tool_completed(
        self,
        tool: str,
        *,  # noqa: D401 - completion of a tool
        ok: bool,
        step_id: str | None = None,
        attempt_id: str | None = None,
        tool_execution_id: str | None = None,
        duration_seconds: float | None = None,
    ) -> JournalEntry:
        kind = JournalKind.TOOL_COMPLETED if ok else JournalKind.TOOL_FAILED
        return self._record(
            kind,
            step_id=step_id,
            attempt_id=attempt_id,
            tool_execution_id=tool_execution_id,
            payload={
                "tool": tool,
                "ok": ok,
                "duration_seconds": duration_seconds,
            },
        )

    def approval_requested(self, tool: str, reason: str) -> JournalEntry:
        return self._record(
            JournalKind.APPROVAL_REQUESTED, payload={"tool": tool, "reason": reason}
        )

    def recovery_started(self, kind: str, **extra: Any) -> JournalEntry:
        return self._record(
            JournalKind.RECOVERY_STARTED, payload={"recovery": kind, **extra}
        )

    def task_completed(self, final_text: str | None = None, **extra: Any) -> JournalEntry:
        return self._record(
            JournalKind.TASK_COMPLETED, payload={"final_text": final_text, **extra}
        )

    def task_failed(self, reason: str, **extra: Any) -> JournalEntry:
        return self._record(
            JournalKind.TASK_FAILED, payload={"reason": reason, **extra}
        )

    def task_cancelled(self, iteration: int | None = None) -> JournalEntry:
        return self._record(
            JournalKind.TASK_CANCELLED, payload={"iteration": iteration}
        )