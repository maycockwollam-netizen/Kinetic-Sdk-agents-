"""Unit tests for the execution journal (M4).

Covers ``kinetic_sdk/agent/journal.py``: the append-only contract, sequence
ordering, schema versioning, JSON-file durability + corruption handling,
redaction of secrets and the :class:`JournalRecorder` lifecycle markers.
"""

from __future__ import annotations

import json

import pytest

from kinetic_sdk.agent import (
    JOURNAL_SCHEMA_VERSION,
    InMemoryJournal,
    JournalEntry,
    JournalKind,
    JournalRecorder,
    JsonFileJournal,
)
from kinetic_sdk.agent.journal import JournalStoreError, validate_entry


def test_in_memory_journal_assigns_contiguous_sequences():
    journal = InMemoryJournal()
    recorder = JournalRecorder(journal, correlation_id="corr", task_id="t1")
    recorder.task_created("goal")
    recorder.tool_requested("read", tool_execution_id="call-1")
    recorder.tool_completed("read", ok=True, tool_execution_id="call-1")
    recorder.task_completed("final")
    assert [e.sequence for e in journal.entries()] == [0, 1, 2, 3]
    assert journal.entries()[0].correlation_id == "corr"
    assert journal.entries()[3].kind is JournalKind.TASK_COMPLETED


def test_recorder_correlation_and_task_scoping():
    journal = InMemoryJournal()
    JournalRecorder(journal, correlation_id="c", task_id="t").task_plan_created(1, ["s1", "s2"])
    entry = journal.entries()[0]
    assert entry.task_id == "t"
    assert entry.correlation_id == "c"  # task_id is not the correlation, explicit wins


def test_secret_redaction_in_payloads():
    journal = InMemoryJournal()
    recorder = JournalRecorder(journal, correlation_id="c")
    recorder.task_failed("credential leak ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef here")
    assert len(journal.entries()) == 1
    assert "ghp_" not in json.dumps(journal.entries()[0].payload)
    assert "[REDACTED]" in journal.entries()[0].payload["reason"]


def test_validate_entry_rejects_bad_kind_and_schema():
    assert validate_entry({"schema_version": JOURNAL_SCHEMA_VERSION, "sequence": 0, "timestamp": "x", "kind": "nope", "correlation_id": "c", "payload": {}})
    assert validate_entry({"sequence": 0, "timestamp": "x", "kind": "task.created", "correlation_id": "c", "payload": {}})
    assert not validate_entry({"schema_version": JOURNAL_SCHEMA_VERSION, "sequence": 0, "timestamp": "x", "kind": "task.created", "correlation_id": "c", "payload": {}})


def test_json_file_journal_roundtrip_and_sequence_contiguity(tmp_path):
    path = tmp_path / "journal.jsonl"
    journal = JsonFileJournal(path)
    JournalRecorder(journal, correlation_id="c", task_id="t").task_created("g")
    JournalRecorder(journal, correlation_id="c", task_id="t").task_completed()
    loaded = JsonFileJournal(path).entries()
    assert [e.sequence for e in loaded] == [0, 1]
    assert loaded[0].task_id == "t"
    # duplicate open does not duplicate entries (index rebuilt from file)
    assert len(loaded) == 2


def test_json_file_journal_ignores_partial_trailing_line(tmp_path):
    path = tmp_path / "journal.jsonl"
    journal = JsonFileJournal(path)
    journal.append(JournalEntry(sequence=0, timestamp="t", kind=JournalKind.TASK_CREATED, correlation_id="c"))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"schema_version":1,' + "x" * 40)  # partial line from a crash
    assert [e.sequence for e in JsonFileJournal(path).entries()] == [0]


def test_json_file_journal_rejects_corrupt_full_line(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text('{"schema_version":1,"sequence":0,"timestamp":"t","kind":"bad","correlation_id":"c"}\n', encoding="utf-8")
    with pytest.raises(JournalStoreError):
        JsonFileJournal(path).entries()


def test_json_file_journal_rejects_sequence_gap(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text(
        '{"schema_version":1,"sequence":0,"timestamp":"t","kind":"task.created","correlation_id":"c"}\n'
        '{"schema_version":1,"sequence":9,"timestamp":"t","kind":"task.created","correlation_id":"c"}\n',
        encoding="utf-8",
    )
    with pytest.raises(JournalStoreError, match="gap"):
        JsonFileJournal(path).entries()


def test_json_file_journal_clear(tmp_path):
    path = tmp_path / "journal.jsonl"
    journal = JsonFileJournal(path)
    JournalRecorder(journal, correlation_id="c").task_created("g")
    journal.clear()
    assert journal.entries() == ()


def test_approval_requested_and_recovery_markers():
    journal = InMemoryJournal()
    recorder = JournalRecorder(journal, correlation_id="c")
    recorder.approval_requested("git", "force push")
    recorder.recovery_started("resume")
    kinds = [e.kind.value for e in journal.entries()]
    assert kinds == ["approval.requested", "recovery.started"]