"""Task ownership and leases (M5, PR #190).

Part 5.4 demands that two runtime instances never continue the same task
simultaneously (duplicate/concurrent resume). This module provides a
single-process :class:`TaskOwnershipRegistry` with TTL leases:

* ``try_acquire`` — succeeds only when no live (unexpired) lease exists or the
  lease is held by the same owner (re-acquire is a no-op success).
* ``renew`` — owner extends its lease.
* ``release`` — owner releases (idempotent; a stale owner cannot steal).
* expired leases are treated as **stale** (owner crashed) and can be
  re-acquired — but an expired lease is NOT evidence about external side
  effects (that is the journal's job).

Scope: **single process**. Multi-process/host coordination is out of scope
(Part 7.1 / 15); the API is deliberately small so a distributed lease can
replace it behind the same boundary later.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

__all__ = ["TaskLease", "TaskOwnership", "TaskOwnershipError", "TaskOwnershipRegistry"]


class TaskOwnershipError(RuntimeError):
    """A lease could not be acquired (task busy) or is not held by this owner."""


@dataclass(frozen=True)
class TaskLease:
    """A successfully acquired ownership grant."""

    task_id: str
    owner_id: str
    ttl_seconds: float
    expires_at: float  # monotonic clock (time.monotonic)

    def is_expired(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return now >= self.expires_at


class TaskOwnership:
    """Mutable lease state for one task (internal to the registry)."""

    def __init__(self, lease: TaskLease) -> None:
        self.lease = lease


class TaskOwnershipRegistry:
    """In-process, thread-safe task lease registry.

    Guarantees (single-process): at most one live owner per task; a stale
    (expired) lease can be taken over; only the current owner may renew or
    release; re-acquisition by the same owner is a no-op success.
    """

    def __init__(self, default_ttl: float = 60.0) -> None:
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")
        self._default_ttl = default_ttl
        self._leases: dict[str, TaskOwnership] = {}
        self._lock = threading.Lock()

    def try_acquire(
        self,
        task_id: str,
        owner_id: str,
        ttl_seconds: float | None = None,
    ) -> TaskLease:
        """Try to acquire *task_id* for *owner_id*. Raises when busy."""
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")
        now = time.monotonic()
        with self._lock:
            existing = self._leases.get(task_id)
            if existing is not None and not existing.lease.is_expired(now):
                if existing.lease.owner_id == owner_id:
                    return existing.lease  # re-acquire by same owner: no-op
                raise TaskOwnershipError(
                    f"task {task_id!r} is owned by {existing.lease.owner_id!r}"
                )
            lease = TaskLease(task_id, owner_id, ttl, now + ttl)
            self._leases[task_id] = TaskOwnership(lease)
            return lease

    def renew(self, task_id: str, owner_id: str, ttl_seconds: float | None = None) -> TaskLease:
        """Extend the owner's lease; raises if not the owner."""
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        now = time.monotonic()
        with self._lock:
            existing = self._leases.get(task_id)
            if existing is None:
                raise TaskOwnershipError(f"task {task_id!r} has no lease")
            if existing.lease.owner_id != owner_id:
                raise TaskOwnershipError(
                    f"task {task_id!r} is owned by {existing.lease.owner_id!r}"
                )
            lease = TaskLease(task_id, owner_id, ttl, now + ttl)
            existing.lease = lease
            return lease

    def release(self, task_id: str, owner_id: str) -> bool:
        """Release the lease; idempotent. A non-owner (or absence) is a no-op."""
        with self._lock:
            existing = self._leases.get(task_id)
            if existing is None or existing.lease.owner_id != owner_id:
                return False
            del self._leases[task_id]
            return True

    def is_owner(self, task_id: str, owner_id: str) -> bool:
        with self._lock:
            existing = self._leases.get(task_id)
            return existing is not None and existing.lease.owner_id == owner_id

    def owner(self, task_id: str) -> str | None:
        with self._lock:
            existing = self._leases.get(task_id)
            if existing is None or existing.lease.is_expired():
                return None
            return existing.lease.owner_id

    def release_all(self, owner_id: str) -> int:
        """Release every lease held by *owner_id*; return how many."""
        with self._lock:
            held = [
                task_id
                for task_id, state in self._leases.items()
                if state.lease.owner_id == owner_id
            ]
            for task_id in held:
                del self._leases[task_id]
            return len(held)

    def leases(self) -> list[dict[str, Any]]:
        """Serialisable snapshot (for diagnostics/tests)."""
        with self._lock:
            return [
                {
                    "task_id": state.lease.task_id,
                    "owner_id": state.lease.owner_id,
                    "ttl_seconds": state.lease.ttl_seconds,
                    "expires_at": state.lease.expires_at,
                    "expired": state.lease.is_expired(),
                }
                for state in self._leases.values()
            ]