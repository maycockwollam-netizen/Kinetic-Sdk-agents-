"""Execution idempotency: side-effect classification + outcome registry (M4).

PR #189 derived an ``idempotency_key`` and forwarded it, but nothing recorded
the **outcome** of a tool execution, so a repeated dispatch (repeated resume /
lost response after an external action) could produce a duplicate side
effect. This module closes that gap:

* :class:`SideEffectClass` — explicit classification (read-only /
  idempotent write / non-idempotent / unknown) derived from
  :attr:`~kinetic_sdk.tool.base.Tool.risk_level`.
* :class:`ToolExecutionRegistry` — durable record of
  ``idempotency_key -> (execution_id, side_effect_class, outcome)``.
  ``should_execute`` refuses to re-run an execution whose outcome is
  SUCCEEDED or UNKNOWN, and refuses to auto-retry a non-idempotent/unknown
  side effect after *any* attempt (Part 6.3/6.4).

Guarantee: **at-least-once with known-duplicate prevention**. EXACTLY-ONCE for
external non-idempotent tools is never claimed.
"""

from __future__ import annotations

import sqlite3
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from kinetic_sdk.tool.base import Tool, ToolRiskLevel

__all__ = [
    "ExecutionOutcome",
    "SideEffectClass",
    "SqliteToolExecutionRegistry",
    "ToolExecutionRegistry",
    "InMemoryToolExecutionRegistry",
    "classify_side_effect",
]


class SideEffectClass(str, Enum):
    """How much a tool call changes the outside world (Part 6.3)."""

    READ_ONLY = "read_only"
    IDEMPOTENT_WRITE = "idempotent_write"
    NON_IDEMPOTENT = "non_idempotent"
    UNKNOWN = "unknown"


class ExecutionOutcome(str, Enum):
    """The recorded result of one tool execution (for dedup decisions)."""

    UNKNOWN = "unknown"  # an attempt began but outcome is not known
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def classify_side_effect(tool: Tool) -> SideEffectClass:
    """Map a tool's declared risk level to a side-effect class.

    Conservative default: anything without a known risk level is UNKNOWN and
    therefore never auto-retried (fail-closed).
    """
    risk = getattr(tool, "risk_level", None)
    if risk is ToolRiskLevel.READ_ONLY:
        return SideEffectClass.READ_ONLY
    if risk is ToolRiskLevel.WRITE:
        return SideEffectClass.IDEMPOTENT_WRITE
    if risk is ToolRiskLevel.DESTRUCTIVE:
        return SideEffectClass.NON_IDEMPOTENT
    return SideEffectClass.UNKNOWN


class ToolExecutionRegistry(ABC):
    """Record + consult tool-execution outcomes keyed by idempotency key.

    ``should_execute`` is the single gate used by the loop / runtime before
    dispatching a write/destructive tool:
    * never record → execute;
    * SUCCEEDED or UNKNOWN → don't re-execute;
    * FAILED + READ_ONLY/IDEMPOTENT_WRITE → safe to retry;
    * FAILED + NON_IDEMPOTENT/UNKNOWN side effect → don't auto-retry.
    """

    #: Keys/predictions set when a side effect may already have happened.
    @abstractmethod
    def record_attempt(
        self,
        idempotency_key: str,
        execution_id: str,
        side_effect_class: SideEffectClass,
    ) -> None:
        """Register that *execution_id* is about to run for *key*."""

    @abstractmethod
    def record_outcome(
        self, idempotency_key: str, outcome: ExecutionOutcome
    ) -> None:
        """Record the final outcome for *key*."""

    @abstractmethod
    def outcome(self, idempotency_key: str) -> ExecutionOutcome | None:
        """Last known outcome for *key*, or ``None`` if never attempted."""

    @abstractmethod
    def should_execute(self, idempotency_key: str) -> bool:
        """Whether the loop may dispatch for *key* without risking a duplicate."""

    def clear(self) -> None:
        """Drop all records (tests/ephemeral)."""


class InMemoryToolExecutionRegistry(ToolExecutionRegistry):
    def __init__(self) -> None:
        self._records: dict[str, tuple[str, SideEffectClass, ExecutionOutcome]] = {}
        self._lock = threading.Lock()

    def record_attempt(self, idempotency_key, execution_id, side_effect_class) -> None:
        with self._lock:
            self._records[idempotency_key] = (execution_id, side_effect_class, ExecutionOutcome.UNKNOWN)

    def record_outcome(self, idempotency_key, outcome) -> None:
        with self._lock:
            current = self._records.get(idempotency_key)
            if current is None:
                return
            self._records[idempotency_key] = (current[0], current[1], outcome)

    def outcome(self, idempotency_key) -> ExecutionOutcome | None:
        with self._lock:
            current = self._records.get(idempotency_key)
            return current[2] if current else None

    def should_execute(self, idempotency_key) -> bool:
        with self._lock:
            current = self._records.get(idempotency_key)
        if current is None:
            return True
        outcome = current[2]
        if outcome in {ExecutionOutcome.SUCCEEDED, ExecutionOutcome.UNKNOWN}:
            return False
        if outcome is ExecutionOutcome.FAILED:
            return current[1] in {SideEffectClass.READ_ONLY, SideEffectClass.IDEMPOTENT_WRITE}
        return False

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


class SqliteToolExecutionRegistry(ToolExecutionRegistry):
    """Durable outcome registry surviving a process restart (Part 6.4)."""

    _SCHEMA_VERSION = 1
    _DDL = [
        """
        CREATE TABLE IF NOT EXISTS tool_executions (
            idempotency_key  TEXT PRIMARY KEY,
            execution_id     TEXT NOT NULL,
            side_effect_class TEXT NOT NULL,
            outcome          TEXT NOT NULL,
            updated_at       TEXT NOT NULL
        );
        """,
    ]

    def __init__(self, path: str | Path, *, timeout_s: float = 5.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)};")
        self._lock = threading.Lock()
        version = self._conn.execute("PRAGMA user_version;").fetchone()[0]
        if version < self._SCHEMA_VERSION:
            with self._lock:
                for statement in self._DDL:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version={self._SCHEMA_VERSION};")
                self._conn.commit()
        elif version > self._SCHEMA_VERSION:
            raise RuntimeError(
                f"tool-execution registry schema {version} newer than supported {self._SCHEMA_VERSION}"
            )

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_attempt(self, idempotency_key, execution_id, side_effect_class) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO tool_executions (
                        idempotency_key, execution_id, side_effect_class, outcome, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(idempotency_key) DO UPDATE SET
                        execution_id=excluded.execution_id,
                        side_effect_class=excluded.side_effect_class,
                        updated_at=excluded.updated_at
                    """,
                    (idempotency_key, execution_id, side_effect_class.value, ExecutionOutcome.UNKNOWN.value, self._now()),
                )

    def record_outcome(self, idempotency_key, outcome) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "UPDATE tool_executions SET outcome=?, updated_at=? WHERE idempotency_key=?",
                    (outcome.value, self._now(), idempotency_key),
                )

    def outcome(self, idempotency_key) -> ExecutionOutcome | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT outcome FROM tool_executions WHERE idempotency_key=?;",
                (idempotency_key,),
            ).fetchone()
        if row is None:
            return None
        return ExecutionOutcome(row[0])

    def should_execute(self, idempotency_key) -> bool:
        recorded = self.outcome(idempotency_key)
        if recorded is None:
            return True
        if recorded in {ExecutionOutcome.SUCCEEDED, ExecutionOutcome.UNKNOWN}:
            return False
        # FAILED: only idempotent / read-only side effects may be retried.
        with self._lock:
            row = self._conn.execute(
                "SELECT side_effect_class FROM tool_executions WHERE idempotency_key=?;",
                (idempotency_key,),
            ).fetchone()
        return row is not None and SideEffectClass(row[0]) in {
            SideEffectClass.READ_ONLY,
            SideEffectClass.IDEMPOTENT_WRITE,
        }

    def clear(self) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM tool_executions;")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass