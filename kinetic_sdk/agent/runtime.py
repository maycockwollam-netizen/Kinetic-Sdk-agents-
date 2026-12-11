"""Reliability runtime facade: durable journal + checkpoint + ownership (M6).

A thin composition layer (not a God object) that owns the *durability*
resources a host needs for crash recovery, and provides a deterministic
recovery workflow. It does **not** re-implement the agent loop — a host wires
``Agent``/``AsyncAgent`` (with their opt-in ``journal``/``task_planner``
wiring) and drives the loop itself; this facade owns the lifecycle of journal,
checkpoints and task ownership and answers "can this task resume safely?".

Responsibilities:

* ``begin_task`` / ``checkpoint`` / ``finish_task`` — record the task
  lifecycle markers and persist checkpoints at safe boundaries, guard by a
  task lease (single-process ownership).
* ``recover_task`` — load checkpoint + journal, produce a
  :class:`~kinetic_sdk.agent.recovery.RecoveryDecision`, and ONLY acquire the
  lease when the verdict is ``RESUMABLE``.
* ``shutdown`` — graceful drain + flush + close (Part 8.2).

Scope: **single process, single host** (documented; see ``concurrency``).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from kinetic_sdk.agent.checkpoint_store import (
    CheckpointRecord,
    CheckpointStore,
    CheckpointStoreError,
)
from kinetic_sdk.agent.concurrency import (
    TaskLease,
    TaskOwnershipError,
    TaskOwnershipRegistry,
)
from kinetic_sdk.agent.journal import ExecutionJournal, JournalRecorder
from kinetic_sdk.agent.recovery import (
    RecoveryDecision,
    RecoveryStatus,
    recovery_decision,
)

logger = logging.getLogger(__name__)

__all__ = ["ReliabilityRuntime"]


class ReliabilityRuntime:
    """Owner of a task's durable assets (journal, checkpoints, leases).

    ``owner_id`` is a caller-supplied opaque worker identity (e.g. the agent
    id from ``kinetic_sdk.agent.identity``) used for lease ownership.
    """

    def __init__(
        self,
        *,
        journal: ExecutionJournal,
        checkpoint_store: CheckpointStore,
        ownership: TaskOwnershipRegistry | None = None,
        session_id: str = "",
    ) -> None:
        if journal is None or checkpoint_store is None:
            raise ValueError("journal and checkpoint_store are required")
        self.journal = journal
        self.checkpoint_store = checkpoint_store
        self.ownership = ownership or TaskOwnershipRegistry()
        self.session_id = session_id
        self._closed = False
        self._journal_recorder: JournalRecorder | None = None

    # --- lifecycle ------------------------------------------------------

    def begin_task(
        self,
        task_id: str,
        *,
        goal: str,
        plan: dict[str, Any],
        plan_revision: int,
        completed_steps: list[str],
        pending_steps: list[str],
        runtime_state: dict[str, Any] | None = None,
        owner_id: str,
        journal_sequence: int = 0,
    ) -> TaskLease:
        """Record task creation and take ownership.

        Raises :class:`RuntimeError` if the task is already owned by another
        worker or the runtime is shut down.
        """
        self._ensure_open()
        if self.session_id:
            self._journal_recorder = JournalRecorder(
                self.journal, correlation_id=self.session_id, task_id=task_id
            )
        recorder = self._journal_recorder or JournalRecorder(
            self.journal, correlation_id=task_id, task_id=task_id
        )
        recorder.task_created(goal)
        recorder.task_started()
        recorder.task_plan_created(plan_revision, list(plan.get("steps", [])))
        lease = self.ownership.try_acquire(task_id, owner_id)
        self._save_checkpoint(
            task_id=task_id,
            plan=plan,
            plan_revision=plan_revision,
            completed_steps=completed_steps,
            pending_steps=pending_steps,
            runtime_state=runtime_state or {},
            owner_id=owner_id,
            journal_sequence=journal_sequence,
            recorder=recorder,
        )
        return lease

    def checkpoint(
        self,
        task_id: str,
        *,
        plan: dict[str, Any],
        plan_revision: int,
        completed_steps: list[str],
        pending_steps: list[str],
        runtime_state: dict[str, Any] | None = None,
        owner_id: str,
        journal_sequence: int = 0,
    ) -> str:
        """Persist a checkpoint for an owned task; return its id."""
        self._ensure_open()
        if not self.ownership.is_owner(task_id, owner_id):
            raise RuntimeError(f"task {task_id!r} is not owned by {owner_id!r}")
        recorder = JournalRecorder(
            self.journal, correlation_id=self.session_id or task_id, task_id=task_id
        )
        return self._save_checkpoint(
            task_id=task_id,
            plan=plan,
            plan_revision=plan_revision,
            completed_steps=completed_steps,
            pending_steps=pending_steps,
            runtime_state=runtime_state or {},
            owner_id=owner_id,
            journal_sequence=journal_sequence,
            recorder=recorder,
        )

    def _save_checkpoint(self, *, task_id, plan, plan_revision, completed_steps,
                         pending_steps, runtime_state, owner_id, journal_sequence,
                         recorder: JournalRecorder) -> str:
        record = CheckpointRecord.from_plan(
            task_id=task_id,
            plan=plan,
            plan_revision=plan_revision,
            completed_steps=completed_steps,
            pending_steps=pending_steps,
            runtime_state=runtime_state,
            journal_sequence=journal_sequence,
            session_id=self.session_id,
        )
        checkpoint_id = self.checkpoint_store.save(record)
        recorder.checkpoint_created(checkpoint_id, journal_sequence)
        return checkpoint_id

    def finish_task(
        self,
        task_id: str,
        *,
        owner_id: str,
        outcome: str = "completed",
        final_text: str | None = None,
    ) -> None:
        """Record task completion/failure/cancellation and release ownership."""
        self._ensure_open()
        if not self.ownership.is_owner(task_id, owner_id):
            raise RuntimeError(f"task {task_id!r} is not owned by {owner_id!r}")
        recorder = JournalRecorder(
            self.journal, correlation_id=self.session_id or task_id, task_id=task_id
        )
        if outcome == "completed":
            recorder.task_completed(final_text)
        elif outcome == "cancelled":
            recorder.task_cancelled()
        else:
            recorder.task_failed(outcome)
        self.ownership.release(task_id, owner_id)

    # --- recovery -------------------------------------------------------

    def recover_task(
        self,
        task_id: str,
        *,
        owner_id: str,
        journal_problems: list[str] | None = None,
    ) -> RecoveryDecision:
        """Load checkpoint + journal and decide whether the task can resume.

        When the verdict is :class:`RecoveryStatus.RESUMABLE` the lease is
        acquired (raises :class:`RuntimeError` if another worker holds it).
        The caller must then rebuild the execution and resume.
        """
        self._ensure_open()
        checkpoint = self._load_checkpoint_checked(task_id)
        entries = self.journal.read(task_id=task_id)
        decision = recovery_decision(
            task_id=task_id,
            checkpoint=checkpoint,
            journal_entries=entries,
            journal_problems=journal_problems,
        )
        if decision.status is RecoveryStatus.RESUMABLE:
            try:
                self.ownership.try_acquire(task_id, owner_id)
            except TaskOwnershipError as exc:
                raise RuntimeError(
                    f"task {task_id!r} is already being resumed by another worker"
                ) from exc
        return decision

    def _load_checkpoint_checked(self, task_id: str) -> CheckpointRecord | None:
        try:
            return self.checkpoint_store.load(task_id)
        except CheckpointStoreError as exc:
            logger.warning("checkpoint for %s failed validation: %s", task_id, exc)
            raise

    # --- shutdown (Part 8.2) --------------------------------------------

    def shutdown(
        self,
        *,
        owner_id: str | None = None,
        deadline: float | None = None,
    ) -> None:
        """Graceful shutdown: flush journal, release leases, close stores.

        ``owner_id`` — release only that owner's leases, else all.
        ``deadline`` — seconds to wait for an open-drain (best-effort; this
        runtime has no self-owned worker threads, so it is effectively a
        flush+close with a bounded wait guard).
        """
        if self._closed:
            return
        if deadline is not None and deadline < 0:
            raise ValueError("deadline must be non-negative")
        started = time.monotonic()
        self.journal.flush()
        if owner_id is not None:
            self.ownership.release_all(owner_id)
        else:
            self.ownership.release_all("")  # no-op loop over empty
            # release all leases regardless of owner
            for lease in self.ownership.leases():
                self.ownership.release(lease["task_id"], lease["owner_id"])
        self.journal.close()
        self._close_store()
        self._closed = True
        if deadline is not None:
            elapsed = time.monotonic() - started
            if elapsed > deadline:
                logger.warning("shutdown exceeded deadline (%.3fs > %.3fs)", elapsed, deadline)

    def _close_store(self) -> None:
        close = getattr(self.checkpoint_store, "close", None)
        if callable(close):
            close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("runtime has been shut down")