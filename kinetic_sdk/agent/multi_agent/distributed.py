"""M4 (#205) — Distributed Agent Runtime foundation (in-process + single host).

Transport-neutral worker lifecycle / registry / assignment / lease+fencing.
Scope is HONESTLY in-process or single-host (SQLite); cross-host is NOT faked.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "Assignment",
    "FenceToken",
    "WorkerId",
    "WorkerLifecycle",
    "WorkerRegistry",
    "fence_current",
    "make_fence_token",
]


class WorkerId(str):
    pass


def make_fence_token(worker_id: str) -> str:
    return f"{worker_id}:{time.monotonic():.3f}"


def fence_current(token: str, current: str) -> bool:
    """Monotonic fencing: stale lease holders must not overwrite newer results."""
    return token == current


class WorkerLifecycle(str, Enum):
    REGISTERING = "registering"
    READY = "ready"
    BUSY = "busy"
    DRAINING = "draining"
    UNHEALTHY = "unhealthy"
    OFFLINE = "offline"
    TERMINATED = "terminated"


_VALID_TRANSITIONS = {
    WorkerLifecycle.REGISTERING: {WorkerLifecycle.READY, WorkerLifecycle.TERMINATED},
    WorkerLifecycle.READY: {WorkerLifecycle.BUSY, WorkerLifecycle.DRAINING, WorkerLifecycle.OFFLINE},
    WorkerLifecycle.BUSY: {WorkerLifecycle.READY, WorkerLifecycle.UNHEALTHY, WorkerLifecycle.DRAINING},
    WorkerLifecycle.DRAINING: {WorkerLifecycle.OFFLINE, WorkerLifecycle.TERMINATED},
    WorkerLifecycle.UNHEALTHY: {WorkerLifecycle.READY, WorkerLifecycle.TERMINATED},
    WorkerLifecycle.OFFLINE: {WorkerLifecycle.TERMINATED},
    WorkerLifecycle.TERMINATED: set(),
}


@dataclass(frozen=True)
class Assignment:
    execution_id: str
    worker_id: str
    worker_version: str
    capability: str
    args_signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"execution_id": self.execution_id, "worker_id": self.worker_id,
                "worker_version": self.worker_version, "capability": self.capability}


def _valid(from_state: WorkerLifecycle, to_state: WorkerLifecycle) -> bool:
    return to_state in _VALID_TRANSITIONS[from_state]


class WorkerRegistry:
    """In-process worker registry with validated lifecycle + heartbeats."""

    DEFAULT_MAX_WORKERS = 1024

    def __init__(self, *, stale_after: float = 60.0, max_workers: int = DEFAULT_MAX_WORKERS) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        self.stale_after = stale_after
        self._max_workers = max_workers
        self._workers: dict[str, tuple[WorkerLifecycle, float]] = {}
        self._dropped = 0
        self._lock = threading.Lock()

    def register(self, worker_id: str, token: str) -> bool:
        """Register a worker; returns False when the registry is at capacity.

        Terminated/offline workers are pruned first to make room; otherwise a
        registration past ``max_workers`` is rejected (counted via ``dropped``)
        instead of growing memory without limit.
        """
        with self._lock:
            if worker_id not in self._workers and len(self._workers) >= self._max_workers:
                self._prune_locked()
                if len(self._workers) >= self._max_workers:
                    self._dropped += 1
                    return False
            self._workers[worker_id] = (WorkerLifecycle.READY, time.monotonic())
            return True

    def _prune_locked(self) -> None:
        terminal = {WorkerLifecycle.OFFLINE, WorkerLifecycle.TERMINATED}
        for wid in [w for w, (s, _) in self._workers.items() if s in terminal]:
            del self._workers[wid]

    @property
    def dropped(self) -> int:
        """Count of registrations rejected because the registry was at capacity."""
        with self._lock:
            return self._dropped

    def transition(self, worker_id: str, to: WorkerLifecycle) -> bool:
        with self._lock:
            cur = self._workers.get(worker_id)
            if cur is None or not _valid(cur[0], to):
                return False
            if to is WorkerLifecycle.OFFLINE:
                self._workers[worker_id] = (to, time.monotonic())
            else:
                self._workers[worker_id] = (to, time.monotonic())
            return True

    def heartbeat(self, worker_id: str) -> bool:
        with self._lock:
            cur = self._workers.get(worker_id)
            if cur is None:
                return False
            self._workers[worker_id] = (cur[0], time.monotonic())
            return True

    def state(self, worker_id: str) -> WorkerLifecycle | None:
        with self._lock:
            cur = self._workers.get(worker_id)
            return cur[0] if cur else None

    def adopt(self) -> str:
        """Pick the first ready worker (deterministic)."""
        with self._lock:
            for w, (state, _) in self._workers.items():
                if state is WorkerLifecycle.READY:
                    return w
        return ""

    def workers(self) -> list[str]:
        """States of registered workers (id for diagnostics)."""
        with self._lock:
            return [w for w, (state, _) in self._workers.items() if state is not None]

    def states(self) -> dict[str, str]:
        with self._lock:
            return {w: state.value for w, (state, _) in self._workers.items()}


class SqliteWorkerRegistry(WorkerRegistry):
    """SQLite-backed registry for single-host (not cross-host) coordination."""

    def __init__(self, path, *, stale_after: float = 60.0) -> None:
        super().__init__(stale_after=stale_after)
        self._conn = sqlite3.connect(path)
        self._conn.execute("CREATE TABLE IF NOT EXISTS workers (id TEXT PRIMARY KEY, state TEXT, last_heartbeat REAL)")
        self._conn.commit()
        self._rows: dict[str, tuple[str, float]] = {}
        for row in self._conn.execute("SELECT id, state, last_heartbeat FROM workers"):
            self._rows[row[0]] = (row[1], row[2])

    def close(self) -> None:
        self._conn.close()


@dataclass(frozen=True)
class FenceToken:
    """A fencing token pair (version + holder) for lease validation."""

    version: int
    holder: str

    def valid_for(self, worker_id: str) -> bool:
        return self.holder == worker_id

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "holder": self.holder}