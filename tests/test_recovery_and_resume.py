"""M3/M7 crash-recovery + safe-resume + ReliabilityRuntime tests."""

from __future__ import annotations

import pytest

from kinetic_sdk.agent import (
    InMemoryCheckpointStore,
    InMemoryJournal,
    JournalRecorder,
    RecoveryDecision,
    RecoveryStatus,
    ReliabilityRuntime,
)
from kinetic_sdk.agent.checkpoint_store import CheckpointRecord
from kinetic_sdk.agent.recovery import recovery_decision


def _ckpt(task_id="t1"):
    return CheckpointRecord.from_plan(
        task_id=task_id, plan={"goal": "g", "steps": []}, plan_revision=1,
        completed_steps=["a"], pending_steps=["b"], journal_sequence=7,
    )


def test_recovery_decision_resumable_without_open_executions():
    j = InMemoryJournal()
    JournalRecorder(j, correlation_id="c", task_id="t1").task_created("g")
    JournalRecorder(j, correlation_id="c", task_id="t1").tool_completed("work", ok=True, tool_execution_id="e1")
    decision = recovery_decision("t1", checkpoint=_ckpt(), journal_entries=j.entries())
    assert decision.status is RecoveryStatus.RESUMABLE
    assert decision.checkpoint is not None


def test_recovery_decision_needs_reconciliation_on_unknown_outcome():
    j = InMemoryJournal()
    JournalRecorder(j, correlation_id="c", task_id="t1").tool_execution_started("work", tool_execution_id="e1")
    decision = recovery_decision("t1", checkpoint=_ckpt(), journal_entries=j.entries())
    assert decision.status is RecoveryStatus.NEEDS_RECONCILIATION
    assert decision.unknown_executions
    assert any("unknown" in r for r in decision.reasons)


def test_recovery_decision_needs_approval_when_pending():
    j = InMemoryJournal()
    JournalRecorder(j, correlation_id="c", task_id="t1").approval_requested("git", "force")
    decision = recovery_decision("t1", checkpoint=_ckpt(), journal_entries=j.entries())
    assert decision.status is RecoveryStatus.NEEDS_APPROVAL
    # approval resolved => resumable again
    JournalRecorder(j, correlation_id="c", task_id="t1").approval_resolved("git", True)
    assert recovery_decision("t1", checkpoint=_ckpt(), journal_entries=j.entries()).status is RecoveryStatus.RESUMABLE


def test_recovery_decision_unrecoverable_without_checkpoint():
    decision = recovery_decision("t1", checkpoint=None, journal_entries=[])
    assert decision.status is RecoveryStatus.UNRECOVERABLE


def test_recovery_decision_unrecoverable_on_journal_problems():
    decision = recovery_decision("t1", checkpoint=_ckpt(), journal_entries=[], journal_problems=["gap"])
    assert decision.status is RecoveryStatus.UNRECOVERABLE
    assert decision.journal_problems == ["gap"]


def test_recovery_decision_is_a_recovery_decision():
    assert isinstance(recovery_decision("t1", checkpoint=_ckpt(), journal_entries=[]), RecoveryDecision)


def test_runtime_begin_checkpoint_finish_and_recover():
    journal = InMemoryJournal()
    store = InMemoryCheckpointStore()
    rt = ReliabilityRuntime(journal=journal, checkpoint_store=store, session_id="s1")
    rt.begin_task(
        "t1", goal="g", plan={"goal": "g", "steps": []}, plan_revision=1,
        completed_steps=[], pending_steps=["a"], owner_id="w1",
    )
    rt.checkpoint("t1", plan={"goal": "g"}, plan_revision=1, completed_steps=["a"],
                  pending_steps=["b"], owner_id="w1", journal_sequence=3)
    assert store.load("t1").completed_steps == ("a",)
    rt.finish_task("t1", owner_id="w1", outcome="completed")
    # after finish, ownership released; recovery still possible from store
    decision = rt.recover_task("t1", owner_id="w2")
    assert decision.status is RecoveryStatus.RESUMABLE


def test_runtime_recover_task_acquires_ownership_and_blocks_second_worker():
    journal = InMemoryJournal()
    JournalRecorder(journal, correlation_id="c", task_id="t1").task_created("g")
    store = InMemoryCheckpointStore(); store.save(_ckpt("t1"))
    rt = ReliabilityRuntime(journal=journal, checkpoint_store=store)
    decision = rt.recover_task("t1", owner_id="w1")
    assert decision.status is RecoveryStatus.RESUMABLE
    assert rt.ownership.is_owner("t1", "w1")
    with pytest.raises(RuntimeError):
        rt.recover_task("t1", owner_id="w2")


def test_runtime_shutdown_flushes_and_closes():
    journal = InMemoryJournal()
    store = InMemoryCheckpointStore()
    rt = ReliabilityRuntime(journal=journal, checkpoint_store=store)
    rt.begin_task("t1", goal="g", plan={"goal": "g"}, plan_revision=1,
                  completed_steps=[], pending_steps=["a"], owner_id="w1")
    rt.shutdown(owner_id="w1")
    with pytest.raises(RuntimeError):
        rt.begin_task("t2", goal="g", plan={"goal": "g"}, plan_revision=1,
                      completed_steps=[], pending_steps=["a"], owner_id="w1")


def test_crash_resume_workflow_preserves_completed_steps():
    """Simulate a crash+restart on in-memory stores and resume a task."""
    journal = InMemoryJournal()
    store = InMemoryCheckpointStore()
    rt = ReliabilityRuntime(journal=journal, checkpoint_store=store)

    # Phase 1: begin + step 'a' completed, checkpoint. Then "crash" (new rt).
    rt.begin_task("t1", goal="g", plan={"goal": "g", "steps": [{"step_id": "a"}, {"step_id": "b"}]},
                  plan_revision=1, completed_steps=[], pending_steps=["a", "b"], owner_id="w1")
    rt.checkpoint("t1", plan={"goal": "g"}, plan_revision=1, completed_steps=["a"],
                  pending_steps=["b"], owner_id="w1", journal_sequence=2)
    # owner "crash" without releasing -> stale lease must allow takeover after TTL

    rt2 = ReliabilityRuntime(journal=journal, checkpoint_store=store)
    decision = rt2.recover_task("t1", owner_id="w2")
    assert decision.status is RecoveryStatus.RESUMABLE
    # completed step a preserved
    assert decision.checkpoint.completed_steps == ("a",)
    assert decision.checkpoint.pending_steps == ("b",)