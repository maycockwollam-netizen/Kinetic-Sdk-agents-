# Crash recovery (M3) — `agent/recovery.py` + `agent/runtime.py`

## Workflow
`ReliabilityRuntime.recover_task(task_id, owner_id)`:
1. load checkpoint (validated) → `CheckpointCorruptionError` propagates;
2. read the journal for the task; `recovery_decision(...)`:
   - corrupt journal / no checkpoint → `UNRECOVERABLE`;
   - `tool.*` with no completion → `NEEDS_RECONCILIATION` (unknown outcome);
   - pending approval → `NEEDS_APPROVAL`;
   - else → `RESUMABLE`;
3. on `RESUMABLE` only, acquire the lease (rejects concurrent resume).

## Taxonomy
`RecoveryCategory` now includes `UNKNOWN_OUTCOME` (never auto-retried) and
`TASK_TIMEOUT`; journal corruption maps to the abort path. `classify_tool_result`
/ `classify_exception` stay as the taxonomy entry points.

## Safe resume
`Agent.restore_task_plan(plan)` seeds the recovered plan; `_setup_task_execution`
adopts it verbatim (step statuses preserved), so completed steps are never
re-run. Resume requires `RESUMABLE`; no blind retry of unknown outcomes.
