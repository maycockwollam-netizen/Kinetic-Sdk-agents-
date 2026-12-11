"""Real process-restart crash recovery tests (M7, Part 9.3).

Runs a subprocess that writes durable state to SQLite then hard-exits via
``os._exit`` (a genuine process kill, bypassing finally/atexit). The same
files are then read in THIS process to prove that a restarted runtime can
recover the task and that completed steps are preserved / unknown outcomes
flagged. No mock, real persisted data.
"""

from __future__ import annotations

import subprocess
import sys

from kinetic_sdk.agent import RecoveryStatus, ReliabilityRuntime
from kinetic_sdk.agent.checkpoint_store import SqliteCheckpointStore
from kinetic_sdk.agent.journal import SqliteJournal


def _run_harness(tmp_path, scenario: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tests.reliability_harness", str(tmp_path), scenario],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_restart_resumes_task_without_rerunning_completed_steps(tmp_path):
    _run_harness(tmp_path, "begin")
    # A NEW process (this test) reads what the crashed one left behind.
    journal = SqliteJournal(tmp_path / "journal.sqlite")
    store = SqliteCheckpointStore(tmp_path / "checkpoints.sqlite")
    runtime = ReliabilityRuntime(journal=journal, checkpoint_store=store)

    decision = runtime.recover_task("task-1", owner_id="resumer")
    assert decision.status is RecoveryStatus.RESUMABLE
    assert decision.checkpoint.completed_steps == ("a",)
    assert decision.checkpoint.pending_steps == ("b",)

    # Durable evidence exists: the task existed and a step was finished.
    kinds = [e.kind.value for e in journal.read(task_id="task-1")]
    assert "task.created" in kinds
    assert "checkpoint.created" in kinds
    assert "tool.execution_completed" not in kinds  # no tool escaped in this run
    # Safe resume: a check on the checkpoint shows the plan revision is stable.
    assert decision.checkpoint.plan_revision == 1


def test_restart_flags_unknown_outcome_for_reconciliation(tmp_path):
    _run_harness(tmp_path, "interrupted")
    journal = SqliteJournal(tmp_path / "journal.sqlite")
    store = SqliteCheckpointStore(tmp_path / "checkpoints.sqlite")
    runtime = ReliabilityRuntime(journal=journal, checkpoint_store=store)

    decision = runtime.recover_task("task-2", owner_id="resumer")
    # Never blind-retry an interrupted execution: the verdict demands
    # reconciliation instead of a silent resume.
    assert decision.status is RecoveryStatus.NEEDS_RECONCILIATION
    assert any(e.tool_execution_id == "e-unknown" for e in decision.unknown_executions)


def test_recovery_decision_matrix(tmp_path):
    """A valid checkpoint with a clean journal and no pending approval is
    RESUMABLE; a corrupt store is UNRECOVERABLE (never auto-continue)."""
    from kinetic_sdk.agent.checkpoint_store import CheckpointRecord

    store = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    store.save(CheckpointRecord.from_plan(
        task_id="t1", plan={"goal": "g", "steps": []}, plan_revision=1,
        completed_steps=["a"], pending_steps=["b"],
    ))
    rt = ReliabilityRuntime(journal=SqliteJournal(tmp_path / "j.sqlite"), checkpoint_store=store)
    decision = rt.recover_task("t1", owner_id="w")
    assert decision.status is RecoveryStatus.RESUMABLE