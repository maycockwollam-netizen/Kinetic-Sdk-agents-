"""Subprocess harness for REAL process-restart crash recovery tests (M7).

Run as::

    python -m tests.reliability_harness <db_dir> <scenario>

Scenarios a process executes and then hard-exits via ``os._exit`` (bypassing
``finally``/``atexit`` so it truly simulates a crash):

* ``begin``        — begin a task, complete step 'a', checkpoint, then crash
                     (without finishing) -> phase 2 should find a RESUMABLE
                     checkpoint with completed_steps == ['a'].
* ``interrupted``  — begin a task, write a ``tool.execution_started`` without a
                     completed marker, checkpoint, then crash -> phase 2 must
                     report NEEDS_RECONCILIATION (never blind retry).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from kinetic_sdk.agent import ReliabilityRuntime
from kinetic_sdk.agent.checkpoint_store import SqliteCheckpointStore
from kinetic_sdk.agent.journal import JournalRecorder, SqliteJournal


def _plan(steps: list[dict]) -> dict:
    return {"goal": "g", "steps": steps}


def main() -> None:
    db_dir = Path(sys.argv[1])
    scenario = sys.argv[2]
    runner = ReliabilityRuntime(
        journal=SqliteJournal(db_dir / "journal.sqlite"),
        checkpoint_store=SqliteCheckpointStore(db_dir / "checkpoints.sqlite"),
        session_id="harness-session",
    )
    if scenario == "begin":
        runner.begin_task(
            "task-1", goal="g", plan=_plan([{"step_id": "a"}, {"step_id": "b"}]),
            plan_revision=1, completed_steps=[], pending_steps=["a", "b"], owner_id="w1",
        )
        runner.checkpoint(
            "task-1", plan=_plan([{"step_id": "a"}, {"step_id": "b"}]),
            plan_revision=1, completed_steps=["a"], pending_steps=["b"],
            owner_id="w1", journal_sequence=3,
        )
    elif scenario == "interrupted":
        JournalRecorder(
            SqliteJournal(db_dir / "journal.sqlite"),
            correlation_id="h", task_id="task-2",
        ).tool_execution_started("work", tool_execution_id="e-unknown")
        runner.begin_task(
            "task-2", goal="g", plan=_plan([{"step_id": "a"}]),
            plan_revision=1, completed_steps=[], pending_steps=["a"], owner_id="w1",
        )
        runner.checkpoint(
            "task-2", plan=_plan([{"step_id": "a"}]), plan_revision=1,
            completed_steps=[], pending_steps=["a"], owner_id="w1", journal_sequence=5,
        )
    else:
        raise SystemExit(f"unknown scenario {scenario}")
    # Hard crash: do NOT let Python run __del__/atexit/finally.
    os._exit(0)


if __name__ == "__main__":
    main()