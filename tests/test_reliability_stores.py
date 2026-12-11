"""Reliability-store integration tests (M7, PR #190).

Validates the persistent backends behind crash recovery: ``SqliteJournal``
and ``SqliteCheckpointStore`` — including what survives a real process
restart (reopen), schema/migration handling, corruption detection, atomicity
and concurrency safety.
"""

from __future__ import annotations

import concurrent.futures
import sqlite3

import pytest

from kinetic_sdk.agent import (
    CheckpointCorruptionError,
    CheckpointRecord,
    JournalKind,
    SqliteCheckpointStore,
    SqliteJournal,
)
from kinetic_sdk.agent.journal import JournalRecorder, incomplete_history


def _make_journal(tmp_path) -> SqliteJournal:
    return SqliteJournal(tmp_path / "journal.sqlite")


def _ckpt(task_id="t1") -> CheckpointRecord:
    return CheckpointRecord.from_plan(
        task_id=task_id, plan={"goal": "g", "steps": []}, plan_revision=1,
        completed_steps=["a"], pending_steps=["b"], session_id="s", journal_sequence=7,
    )


def test_sqlite_journal_persists_across_reopen(tmp_path):
    j = _make_journal(tmp_path)
    JournalRecorder(j, correlation_id="c", task_id="t1").task_created("g")
    JournalRecorder(j, correlation_id="c", task_id="t1").tool_execution_started("work", tool_execution_id="e1")
    seq = j.entries()[-1].sequence
    j.close()
    # simulate a process restart
    j2 = _make_journal(tmp_path)
    rows = j2.entries()
    assert [e.sequence for e in rows] == [0, 1]
    assert rows[-1].sequence == seq
    assert rows[-1].kind is JournalKind.TOOL_STARTED
    # re-open does not duplicate
    assert len(j2.entries()) == 2


def test_sqlite_journal_flush_and_validate(tmp_path):
    j = _make_journal(tmp_path)
    JournalRecorder(j, correlation_id="c", task_id="t").task_started()
    assert j.validate() == []
    j.flush()
    assert j.validate() == []


def test_sqlite_journal_newer_schema_rejected(tmp_path):
    p = tmp_path / "journal.sqlite"
    conn = sqlite3.connect(str(p))
    conn.execute("PRAGMA user_version=99;")
    conn.commit()
    conn.close()
    with pytest.raises(Exception, match="newer"):  # JournalStoreError subclass
        SqliteJournal(p)


def test_sqlite_journal_integrity_detects_corruption(tmp_path):
    j = _make_journal(tmp_path)
    JournalRecorder(j, correlation_id="c", task_id="t").task_created("g")
    j.close()
    # Overwrite the SQLite magic header so the file is no longer a database.
    raw = bytearray((tmp_path / "journal.sqlite").read_bytes())
    raw[0:16] = b"\x00" * 16
    (tmp_path / "journal.sqlite").write_bytes(bytes(raw))
    with pytest.raises(Exception):  # DatabaseError on open / JournalStoreError
        j2 = SqliteJournal(tmp_path / "journal.sqlite")
        j2.entries()


def test_sqlite_journal_concurrent_append_is_serialised(tmp_path):
    j = _make_journal(tmp_path)
    n = 40

    def append(i: int) -> int:
        return JournalRecorder(j, correlation_id="c", task_id=f"t{i % 4}").task_started()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append, range(n)))
    # Serialised appends => every thread's write landed with a unique
    # contiguous sequence, no gaps/duplicates.
    assert len(j.entries()) == n
    assert [e.sequence for e in j.entries()] == list(range(n))
    assert j.validate() == []


def test_sqlite_checkpoint_store_roundtrip_and_integrity(tmp_path):
    store = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    store.save(_ckpt())
    loaded = store.load("t1")
    assert loaded.completed_steps == ("a",)
    assert loaded.journal_sequence == 7
    assert loaded.integrity  # hash persisted on the record
    store.close()
    # reopen (restart)
    store2 = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    assert store2.load("t1").plan_revision == 1


def test_sqlite_checkpoint_store_detects_checksum_tamper(tmp_path):
    store = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    store.save(_ckpt())
    conn = sqlite3.connect(str(tmp_path / "cp.sqlite"))
    conn.execute("UPDATE checkpoints SET plan_revision=42 WHERE task_id='t1'")
    conn.commit()
    conn.close()
    with pytest.raises(CheckpointCorruptionError):
        store.load("t1")


def test_sqlite_checkpoint_store_detects_bad_json(tmp_path):
    store = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    store.save(_ckpt())
    conn = sqlite3.connect(str(tmp_path / "cp.sqlite"))
    conn.execute("UPDATE checkpoints SET completed_steps='[oops' WHERE task_id='t1'")
    conn.commit()
    conn.close()
    with pytest.raises(CheckpointCorruptionError):
        store.load("t1")


def test_sqlite_checkpoint_store_atomic_replace_single_row(tmp_path):
    store = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    store.save(_ckpt(task_id="t1"))
    store.save(_ckpt(task_id="t1"))  # replace
    assert len(store.list()) == 1


def test_sqlite_checkpoint_store_cleanup_never_touches_active(tmp_path):
    store = SqliteCheckpointStore(tmp_path / "cp.sqlite")
    store.save(_ckpt(task_id="active"))
    store.save(_ckpt(task_id="finished"))
    deleted = store.cleanup(active_task_ids={"active"}, terminal_before="9999-01-01T00:00:00+00:00")
    assert deleted == 1
    assert store.load("active") is not None
    assert store.load("finished") is None
    # keep_last keeps only the N most recent
    store.save(_ckpt(task_id="a")); store.save(_ckpt(task_id="b")); store.save(_ckpt(task_id="c"))
    store.cleanup(active_task_ids=set(), keep_last=2)
    assert {r.task_id for r in store.list()} <= {"a", "b", "c"}


def test_incomplete_history_flags_interrupted_execution():
    from kinetic_sdk.agent import InMemoryJournal

    j = InMemoryJournal()
    r = JournalRecorder(j, correlation_id="c", task_id="t")
    r.tool_execution_started("work", tool_execution_id="e1")
    r.tool_execution_started("work", tool_execution_id="e2")
    r.tool_completed("work", ok=True, tool_execution_id="e1")
    open_ = incomplete_history(j.entries())
    assert [e.tool_execution_id for e in open_] == ["e2"]
    # a reconciler marking UNKNOWN clears the request
    r.tool_execution_unknown("work", tool_execution_id="e2")
    assert incomplete_history(j.entries()) == ()