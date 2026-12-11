"""Persistent checkpoint storage (M2, PR #190).

PR #189's checkpoints were (a) the replay-backed run checkpoint
(``replay/checkpoint.py``, single-slot, for the pending-confirmation pause)
and (b) pure serialisation helpers (``agent/checkpoint.py``). Neither captured
the **task plan** (revision, completed/pending steps) durably, so a crash
could not tell which steps finished.

This module adds a purpose-built, versioned, integrity-checked
:class:`CheckpointStore` that persists exactly the subset needed to resume a
task: plan + plan revision + completed/pending steps + runtime state +
the journal sequence at the time of the save. It is atomic (transactional),
validates on load, and provides retention/cleanup that never deletes an
active task's checkpoint. Runtime-agnostic (no Agent import, no
``asyncio``/``threading`` coupling beyond an internal write lock).

Multi-host coordination is out of scope (single SQLite database file).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHECKPOINT_SCHEMA_VERSION = 1


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CheckpointStoreError(RuntimeError):
    """A checkpoint could not be read/written safely."""


class CheckpointCorruptionError(CheckpointStoreError):
    """A checkpoint failed integrity/schema validation (never auto-skipped)."""


def _integrity_of(record_dict: dict[str, Any]) -> str:
    """Canonical hash of a record's content (everything except ``integrity``)."""
    content = {k: v for k, v in record_dict.items() if k != "integrity"}
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CheckpointRecord:
    """One durable checkpoint of a task's execution state.

    Attributes:
        checkpoint_id: Stable id (new on every save; ``{task_id}@{sequence}``
            style is fine but opaque is safer).
        task_id: Owning task.
        session_id: Optional session correlation (may be ``""``).
        schema_version: :data:`CHECKPOINT_SCHEMA_VERSION`.
        plan_revision: The plan revision this checkpoint captured.
        completed_steps: Step ids already COMPLETED at save time.
        pending_steps: Step ids not yet completed at save time.
        runtime_state: JSON-safe loop/runtime fields needed to resume.
        journal_sequence: Journal sequence at save time (recovery reference).
        created_at: ISO-8601 UTC instant.
        plan: Full ``TaskPlan.to_dict()`` (round-trips the plan for resume).
        metadata: Free-form JSON metadata.
        integrity: :func:`_integrity_of` over the record (verified on load).
    """

    task_id: str
    checkpoint_id: str = ""
    session_id: str = ""
    schema_version: int = CHECKPOINT_SCHEMA_VERSION
    plan_revision: int = 1
    completed_steps: tuple[str, ...] = ()
    pending_steps: tuple[str, ...] = ()
    runtime_state: dict[str, Any] = field(default_factory=dict)
    journal_sequence: int = 0
    created_at: str = field(default_factory=_utcnow_iso)
    plan: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    integrity: str = ""

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("task_id must be non-empty")
        object.__setattr__(self, "completed_steps", tuple(self.completed_steps))
        object.__setattr__(self, "pending_steps", tuple(self.pending_steps))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "checkpoint_id": self.checkpoint_id or f"{self.task_id}@{self.journal_sequence}",
            "session_id": self.session_id,
            "schema_version": self.schema_version,
            "plan_revision": self.plan_revision,
            "completed_steps": list(self.completed_steps),
            "pending_steps": list(self.pending_steps),
            "runtime_state": dict(self.runtime_state),
            "journal_sequence": self.journal_sequence,
            "created_at": self.created_at,
            "plan": dict(self.plan),
            "metadata": dict(self.metadata),
            "integrity": "",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointRecord":
        record = CheckpointRecord(
            task_id=str(data.get("task_id", "")),
            checkpoint_id=str(data.get("checkpoint_id", "")),
            session_id=str(data.get("session_id", "")),
            schema_version=int(data.get("schema_version", CHECKPOINT_SCHEMA_VERSION)),
            plan_revision=int(data.get("plan_revision", 1)),
            completed_steps=tuple(str(x) for x in data.get("completed_steps", [])),
            pending_steps=tuple(str(x) for x in data.get("pending_steps", [])),
            runtime_state=dict(data.get("runtime_state", {})),
            journal_sequence=int(data.get("journal_sequence", 0)),
            created_at=str(data.get("created_at", "")),
            plan=dict(data.get("plan", {})),
            metadata=dict(data.get("metadata", {})),
            integrity=str(data.get("integrity", "")),
        )
        return record

    @classmethod
    def from_plan(
        cls,
        *,
        task_id: str,
        plan: dict[str, Any],
        plan_revision: int,
        completed_steps: list[str],
        pending_steps: list[str],
        session_id: str = "",
        runtime_state: dict[str, Any] | None = None,
        journal_sequence: int = 0,
    ) -> "CheckpointRecord":
        return CheckpointRecord(
            task_id=task_id,
            session_id=session_id,
            plan_revision=plan_revision,
            completed_steps=tuple(completed_steps),
            pending_steps=tuple(pending_steps),
            runtime_state=runtime_state or {},
            journal_sequence=journal_sequence,
            plan=dict(plan),
            checkpoint_id=f"{task_id}@{journal_sequence}",
        )


class CheckpointStore(ABC):
    """Persistent storage for exactly one checkpoint per task (replace-on-save).

    A task's lease is protected by ``cleanup`` refusing to delete ids in
    ``active_task_ids``.
    """

    @abstractmethod
    def save(self, record: CheckpointRecord) -> str:
        """Atomically replace *task*'s checkpoint; return its id."""

    @abstractmethod
    def load(self, task_id: str) -> CheckpointRecord | None:
        """Load + validate; raise :class:`CheckpointCorruptionError` on a bad
        record, return ``None`` when absent."""

    @abstractmethod
    def list(self) -> tuple[CheckpointRecord, ...]:
        """All checkpoints (validated)."""

    @abstractmethod
    def delete(self, task_id: str) -> bool:
        """Remove task's checkpoint; False when absent."""

    def cleanup(
        self,
        *,
        active_task_ids: set[str] | frozenset[str] | None = None,
        terminal_before: str | None = None,
        keep_last: int | None = None,
    ) -> int:
        """Retention policy. Default: no-op (safe).

        Subclasses override; ``active_task_ids`` is always excluded.
        ``terminal_before``/``keep_last`` are advisory and defined per backend.
        """
        return 0


class InMemoryCheckpointStore(CheckpointStore):
    """Test/ephemeral store. Not a durability simulator — use SQLite for that."""

    def __init__(self) -> None:
        self._records: dict[str, CheckpointRecord] = {}
        self._lock = threading.Lock()

    def save(self, record: CheckpointRecord) -> str:
        signed = CheckpointRecord.from_dict({**record.to_dict(), "integrity": _integrity_of(record.to_dict())})
        with self._lock:
            self._records[record.task_id] = signed
        return signed.to_dict()["checkpoint_id"]

    def load(self, task_id: str) -> CheckpointRecord | None:
        with self._lock:
            record = self._records.get(task_id)
        if record is None:
            return None
        _verify(record)
        return record

    def list(self) -> tuple[CheckpointRecord, ...]:
        return tuple(self._records.values())

    def delete(self, task_id: str) -> bool:
        with self._lock:
            return self._records.pop(task_id, None) is not None


class SqliteCheckpointStore(CheckpointStore):
    """SQLite-backed checkpoint store (WAL, transactional, integrity-checked).

    One row per task (``task_id`` primary key); ``save`` replaces a task's
    checkpoint inside a single transaction. Load recomputes the integrity
    hash and raises :class:`CheckpointCorruptionError` on mismatch / wrong
    schema version. ``cleanup`` never deletes ``active_task_ids``.
    """

    _SCHEMA_VERSION = 1
    _DDL = [
        """
        CREATE TABLE IF NOT EXISTS checkpoints (
            task_id         TEXT PRIMARY KEY,
            checkpoint_id   TEXT NOT NULL,
            session_id      TEXT NOT NULL DEFAULT '',
            schema_version  INTEGER NOT NULL,
            plan_revision   INTEGER NOT NULL,
            completed_steps TEXT NOT NULL,
            pending_steps   TEXT NOT NULL,
            runtime_state   TEXT NOT NULL,
            journal_sequence INTEGER NOT NULL,
            created_at      TEXT NOT NULL,
            plan            TEXT NOT NULL,
            metadata        TEXT NOT NULL,
            integrity       TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_ckpt_created ON checkpoints(created_at);",
    ]

    def __init__(self, path: str | Path, *, timeout_s: float = 5.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)};")
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        version = self._conn.execute("PRAGMA user_version;").fetchone()[0]
        if version < self._SCHEMA_VERSION:
            with self._lock:
                for statement in self._DDL:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version={self._SCHEMA_VERSION};")
                self._conn.commit()
        elif version > self._SCHEMA_VERSION:
            raise CheckpointStoreError(
                f"checkpoint schema version {version} newer than supported {self._SCHEMA_VERSION}"
            )

    def save(self, record: CheckpointRecord) -> str:
        signed = {**record.to_dict(), "integrity": _integrity_of(record.to_dict())}
        checkpoint_id = signed["checkpoint_id"]
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO checkpoints (
                        task_id, checkpoint_id, session_id, schema_version,
                        plan_revision, completed_steps, pending_steps,
                        runtime_state, journal_sequence, created_at, plan,
                        metadata, integrity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        checkpoint_id=excluded.checkpoint_id,
                        session_id=excluded.session_id,
                        schema_version=excluded.schema_version,
                        plan_revision=excluded.plan_revision,
                        completed_steps=excluded.completed_steps,
                        pending_steps=excluded.pending_steps,
                        runtime_state=excluded.runtime_state,
                        journal_sequence=excluded.journal_sequence,
                        created_at=excluded.created_at,
                        plan=excluded.plan,
                        metadata=excluded.metadata,
                        integrity=excluded.integrity
                    """,
                    (
                        record.task_id,
                        checkpoint_id,
                        signed["session_id"],
                        signed["schema_version"],
                        signed["plan_revision"],
                        json.dumps(signed["completed_steps"]),
                        json.dumps(signed["pending_steps"]),
                        json.dumps(signed["runtime_state"], default=str),
                        signed["journal_sequence"],
                        signed["created_at"],
                        json.dumps(signed["plan"], default=str),
                        json.dumps(signed["metadata"], default=str),
                        signed["integrity"],
                    ),
                )
        return checkpoint_id

    def _row_to_record(self, row: sqlite3.Row) -> CheckpointRecord:
        def _json_field(name: str) -> Any:
            raw = row[name]
            try:
                return json.loads(raw) if raw else {}
            except json.JSONDecodeError as exc:
                raise CheckpointCorruptionError(
                    f"checkpoint {row['task_id']!r} has corrupt {name}: {exc}"
                ) from exc

        record = CheckpointRecord.from_dict({
            "task_id": row["task_id"],
            "checkpoint_id": row["checkpoint_id"],
            "session_id": row["session_id"],
            "schema_version": row["schema_version"],
            "plan_revision": row["plan_revision"],
            "completed_steps": _json_field("completed_steps"),
            "pending_steps": _json_field("pending_steps"),
            "runtime_state": _json_field("runtime_state"),
            "journal_sequence": row["journal_sequence"],
            "created_at": row["created_at"],
            "plan": _json_field("plan"),
            "metadata": _json_field("metadata"),
            "integrity": row["integrity"],
        })
        _verify(record)
        return record

    def load(self, task_id: str) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE task_id = ?;", (task_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list(self) -> tuple[CheckpointRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM checkpoints ORDER BY created_at ASC;"
            ).fetchall()
        return tuple(self._row_to_record(row) for row in rows)

    def delete(self, task_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM checkpoints WHERE task_id = ?;", (task_id,)
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def cleanup(
        self,
        *,
        active_task_ids: set[str] | frozenset[str] | None = None,
        terminal_before: str | None = None,
        keep_last: int | None = None,
    ) -> int:
        """Retention: delete checkpoints of tasks not in ``active_task_ids``.

        Active tasks are ALWAYS excluded. Optional guards, applied in order:
        ``terminal_before`` — only checkpoints created strictly before this
        ISO timestamp are eligible for deletion; ``keep_last`` — after the
        other filters, keep at most the N most-recent eligible checkpoints and
        delete the rest. Returns how many were deleted.
        """
        active = set(active_task_ids or ())
        rows = self.list()
        eligible = [record for record in rows if record.task_id not in active]
        if terminal_before is not None:
            eligible = [r for r in eligible if r.created_at < terminal_before]
        if keep_last is not None and keep_last > 0:
            eligible.sort(key=lambda r: r.created_at, reverse=True)
            eligible = eligible[keep_last:]
        deleted = 0
        for record in eligible:
            if self.delete(record.task_id):
                deleted += 1
        return deleted

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass


def _verify(record: CheckpointRecord) -> None:
    """Validate schema version + integrity. Raises on mismatch.

    Note: ``record.to_dict()`` intentionally blanks ``integrity`` (it is
    recomputed on save), so the stored hash must come from the record's
    ``integrity`` field, not from ``to_dict()``.
    """
    if record.schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointCorruptionError(
            f"checkpoint schema version {record.schema_version!r} != "
            f"{CHECKPOINT_SCHEMA_VERSION}"
        )
    stored = record.integrity
    if stored and stored != _integrity_of(record.to_dict()):
        raise CheckpointCorruptionError(
            f"checkpoint {record.task_id!r} failed integrity check"
        )