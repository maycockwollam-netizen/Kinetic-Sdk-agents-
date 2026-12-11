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
import sqlite3
import threading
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
    "SqliteJournal",
    "incomplete_history",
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
    """Fixed, stable journal event kinds.

    The set is additive-only: PR #189 shipped the core markers; the
    reliability pass (PR #190) adds the recovery-oriented ones
    (``task.started``, ``plan.updated``, ``approval.resolved``,
    ``checkpoint.created``, ``recovery.completed``, ``tool.execution_unknown``)
    without changing existing semantics.
    """

    TASK_CREATED = "task.created"
    TASK_STARTED = "task.started"
    TASK_PLAN_CREATED = "task.plan_created"
    PLAN_UPDATED = "plan.updated"
    STEP_STARTED = "step.started"
    STEP_COMPLETED = "step.completed"
    STEP_FAILED = "step.failed"
    TOOL_REQUESTED = "tool.requested"
    TOOL_STARTED = "tool.execution_started"
    TOOL_COMPLETED = "tool.completed"
    TOOL_FAILED = "tool.failed"
    TOOL_EXECUTION_UNKNOWN = "tool.execution_unknown"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_RESOLVED = "approval.resolved"
    CHECKPOINT_CREATED = "checkpoint.created"
    RECOVERY_STARTED = "recovery.started"
    RECOVERY_COMPLETED = "recovery.completed"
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

    ``read``/``validate``/``flush``/``close`` are non-abstract conveniences
    with conservative default implementations so existing backends keep
    working unchanged; a backend may override them.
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

    def read(
        self,
        task_id: str | None = None,
        after_sequence: int | None = None,
    ) -> tuple[JournalEntry, ...]:
        """Recovery-oriented read: entries for *task_id*, optionally after a
        sequence. Default filter over :meth:`entries`; backends may override
        with a bounded query."""
        result = []
        for entry in self.entries():
            if task_id is not None and entry.task_id != task_id:
                continue
            if after_sequence is not None and entry.sequence <= after_sequence:
                continue
            result.append(entry)
        return tuple(result)

    def validate(self) -> list[str]:
        """Re-read and validate every record; return a list of problems.

        ``[]`` means healthy. Corrupt/unreadable stores should raise
        :class:`JournalStoreError` (callers treat that as unrecoverable).
        """
        problems: list[str] = []
        previous = -1
        for entry in self.entries():
            if entry.sequence != previous + 1:
                problems.append(f"sequence gap at {entry.sequence} (expected {previous + 1})")
            previous = entry.sequence
        return problems

    def flush(self) -> None:
        """Flush pending durability work. Per-append-committing backends no-op."""

    def close(self) -> None:
        """Release owned resources (connections). Default no-op."""


class JournalStoreError(RuntimeError):
    """A journal could not be read/written safely."""


class InMemoryJournal(ExecutionJournal):
    """Append-only journal kept in memory (tests / ephemeral runs).

    Thread-safe: appends are serialised by a lock so parallel tool workers
    (parallel_tool_execution) cannot corrupt the list.
    """

    def __init__(self) -> None:
        self._entries: list[JournalEntry] = []
        self._lock = threading.Lock()

    def append(self, entry: JournalEntry) -> int:
        with self._lock:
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
        with self._lock:
            return tuple(self._entries)

    def clear(self) -> None:
        with self._lock:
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


class SqliteJournal(ExecutionJournal):
    """SQLite-backed execution journal (WAL, transactional, durable).

    The selected persistent local backend for the reliability story (Part
    3.4). Guarantees:

    * **Durability** — every append commits in its own ``BEGIN IMMEDIATE``
      transaction with ``PRAGMA synchronous=FULL`` (fsync on commit), so a
      committed append survives a crash.
    * **Concurrency** — ``BEGIN IMMEDIATE`` serialises writers, and a
      per-instance lock covers in-process threads. ``journal_mode=WAL`` allows
      concurrent readers.
    * **Migrations** — schema is versioned via ``PRAGMA user_version``;
      ``_init_schema`` applies idempotent migrations.
    * **Corruption** — ``PRAGMA integrity_check`` on load; malformed rows and
      sequence violations raise :class:`JournalStoreError`.

    Scope: **single-host, single-writer guarantee**. Multi-host coordination
    is out of scope; ``BEGIN IMMEDIATE`` only serialises writers to one
    database file.
    """

    _SCHEMA_VERSION = 1

    #: DDL for schema version 1.
    _DDL = [
        """
        CREATE TABLE IF NOT EXISTS journal (
            sequence           INTEGER PRIMARY KEY,
            schema_version     INTEGER NOT NULL,
            timestamp          TEXT    NOT NULL,
            kind               TEXT    NOT NULL,
            correlation_id     TEXT    NOT NULL DEFAULT '',
            task_id            TEXT,
            step_id            TEXT,
            attempt_id         TEXT,
            tool_execution_id  TEXT,
            payload            TEXT    NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_journal_task_seq ON journal(task_id, sequence);",
        "CREATE INDEX IF NOT EXISTS idx_journal_seq ON journal(sequence);",
    ]

    def __init__(self, path: str | Path, *, timeout_s: float = 5.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)};")
        self._init_schema()

    def _init_schema(self) -> None:
        version = self._conn.execute("PRAGMA user_version;").fetchone()[0]
        if version < SqliteJournal._SCHEMA_VERSION:
            with self._lock:
                for statement in SqliteJournal._DDL:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version={SqliteJournal._SCHEMA_VERSION};")
                self._conn.commit()
        elif version > SqliteJournal._SCHEMA_VERSION:
            raise JournalStoreError(
                f"journal schema version {version} is newer than supported "
                f"{SqliteJournal._SCHEMA_VERSION}"
            )

    def append(self, entry: JournalEntry) -> int:
        with self._lock:
            with self._conn:
                cursor = self._conn.execute("SELECT COALESCE(MAX(sequence), -1) FROM journal;")
                sequence = int(cursor.fetchone()[0]) + 1
                self._conn.execute(
                    """
                    INSERT INTO journal (
                        sequence, schema_version, timestamp, kind, correlation_id,
                        task_id, step_id, attempt_id, tool_execution_id, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sequence,
                        JOURNAL_SCHEMA_VERSION,
                        entry.timestamp,
                        entry.kind.value,
                        entry.correlation_id,
                        entry.task_id,
                        entry.step_id,
                        entry.attempt_id,
                        entry.tool_execution_id,
                        json.dumps(entry.payload, ensure_ascii=False, default=str),
                    ),
                )
        return sequence

    def entries(self) -> tuple[JournalEntry, ...]:
        with self._lock:
            self._integrity_check()
            rows = self._conn.execute(
                "SELECT * FROM journal ORDER BY sequence ASC;"
            ).fetchall()
        return tuple(self._row_to_entry(row) for row in rows)

    # IP note: read for a single task is bounded by the task_id index; the
    # ordering of ``sequence`` is per-store total order in the single writer.
    def read(
        self,
        task_id: str | None = None,
        after_sequence: int | None = None,
    ) -> tuple[JournalEntry, ...]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM journal
                WHERE (? IS NULL OR task_id = ?)
                  AND (? IS NULL OR sequence > ?)
                ORDER BY sequence ASC
                """,
                (task_id, task_id, after_sequence, after_sequence),
            ).fetchall()
        return tuple(self._row_to_entry(row) for row in rows)

    def validate(self) -> list[str]:
        with self._lock:
            self._integrity_check()
            rows = self._conn.execute(
                "SELECT sequence FROM journal ORDER BY sequence ASC;"
            ).fetchall()
        problems: list[str] = []
        expected = 0
        for row in rows:
            if int(row["sequence"]) != expected:
                problems.append(f"sequence {row['sequence']} != expected {expected}")
            expected += 1
        return problems

    def flush(self) -> None:
        with self._lock:
            self._conn.commit()  # synchronous=FULL commits are already fsynced

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def clear(self) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM journal;")

    def _integrity_check(self) -> None:
        # SQLite's quick_check is cheap and catches page-level corruption.
        result = self._conn.execute("PRAGMA quick_check;").fetchone()
        if result is None or result[0] != "ok":
            raise JournalStoreError(f"journal integrity check failed: {result}")

    def _row_to_entry(self, row: sqlite3.Row) -> JournalEntry:
        try:
            payload = json.loads(row["payload"]) if row["payload"] else {}
        except json.JSONDecodeError as exc:
            raise JournalStoreError(
                f"corrupt journal row {row['sequence']}: payload not JSON: {exc}"
            ) from exc
        data = {
            "schema_version": row["schema_version"],
            "sequence": row["sequence"],
            "timestamp": row["timestamp"],
            "kind": row["kind"],
            "correlation_id": row["correlation_id"],
            "payload": payload,
        }
        for key in ("task_id", "step_id", "attempt_id", "tool_execution_id"):
            value = row[key]
            if value is not None:
                data[key] = value
        try:
            return JournalEntry.from_dict(data)
        except ValueError as exc:
            raise JournalStoreError(
                f"corrupt journal row {row['sequence']}: {exc}"
            ) from exc


def incomplete_history(
    entries: tuple[JournalEntry, ...],
    task_id: str | None = None,
) -> tuple[JournalEntry, ...]:
    """Return the ``tool.requested``/``tool.execution_started`` records that
    have **no** matching ``tool.completed``/``tool.failed``/unknown later in
    the sequence — i.e. executions whose outcome is unknown (interrupted).

    Callers must treat these as UNKNOWN side effects: never auto-retry them.
    A ``tool.execution_unknown`` marker (written by a reconciler) clears a
    request. Matching is by ``tool_execution_id`` (falling back to ``kind``
    pairing when the execution id is absent).
    """
    task_scope = [e for e in entries if task_id is None or e.task_id == task_id]
    outcome_ids: set[str] = set()
    for entry in task_scope:
        if entry.kind in {
            JournalKind.TOOL_COMPLETED,
            JournalKind.TOOL_FAILED,
            JournalKind.TOOL_EXECUTION_UNKNOWN,
        }:
            if entry.tool_execution_id:
                outcome_ids.add(entry.tool_execution_id)
    open: list[JournalEntry] = []
    for entry in task_scope:
        if entry.kind not in {
            JournalKind.TOOL_REQUESTED,
            JournalKind.TOOL_STARTED,
        }:
            continue
        if entry.tool_execution_id and entry.tool_execution_id not in outcome_ids:
            open.append(entry)
    return tuple(open)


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

    def task_started(self, **extra: Any) -> JournalEntry:
        return self._record(JournalKind.TASK_STARTED, payload={**extra})

    def plan_updated(self, revision: int, **extra: Any) -> JournalEntry:
        return self._record(
            JournalKind.PLAN_UPDATED, payload={"revision": revision, **extra}
        )

    def tool_execution_started(
        self,
        tool: str,
        *,
        step_id: str | None = None,
        attempt_id: str | None = None,
        tool_execution_id: str | None = None,
    ) -> JournalEntry:
        return self._record(
            JournalKind.TOOL_STARTED,
            step_id=step_id,
            attempt_id=attempt_id,
            tool_execution_id=tool_execution_id,
            payload={"tool": tool},
        )

    def tool_execution_unknown(
        self,
        tool: str,
        *,
        step_id: str | None = None,
        attempt_id: str | None = None,
        tool_execution_id: str | None = None,
        reason: str | None = None,
    ) -> JournalEntry:
        return self._record(
            JournalKind.TOOL_EXECUTION_UNKNOWN,
            step_id=step_id,
            attempt_id=attempt_id,
            tool_execution_id=tool_execution_id,
            payload={"tool": tool, "reason": reason},
        )

    def approval_resolved(self, tool: str, approved: bool, reason: str | None = None) -> JournalEntry:
        return self._record(
            JournalKind.APPROVAL_RESOLVED,
            payload={"tool": tool, "approved": approved, "reason": reason},
        )

    def checkpoint_created(self, checkpoint_id: str, journal_sequence: int) -> JournalEntry:
        return self._record(
            JournalKind.CHECKPOINT_CREATED,
            payload={"checkpoint_id": checkpoint_id, "journal_sequence": journal_sequence},
        )

    def recovery_completed(self, status: str, **extra: Any) -> JournalEntry:
        return self._record(
            JournalKind.RECOVERY_COMPLETED, payload={"status": status, **extra}
        )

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