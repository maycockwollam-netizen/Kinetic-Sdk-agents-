# Enterprise Agent Core — Risk Register (M1)

Every finding: file, class/function, evidence, severity, root cause, impact,
recommended fix, required regression test. Severity per Part 2.7.

## P0 — none

No P0 (data-integrity / security / runtime-crash) finding reproduced at
baseline. The context formatter, checkpoint validation, permission gating and
redaction paths all hold under review; the parity suite and 2072-test green
baseline support "not reproduced". (Documented here honestly — no finding
invented to inflate severity.)

## P1 — reliability / architecture

### R-1 (P1) No task/step lifecycle state machine
- File: `agent/planning.py` (`Plan` = goal + `tuple[str, ...]` steps only);
  `agent/agent.py` `_create_plan`; loop has no task object.
- Evidence: `Plan` fields are `goal`, `steps`, `metadata`; no step id/status/
  dependency; `_run_loop` never transitions a "task" — completion = final
  answer (+ optional verification).
- Root cause: planning was added as a minimal opt-in annotation; the loop was
  never extended to track step execution.
- Impact: cannot express multi-step dependencies, per-step status, plan
  revision, replanning bounds, or validated completion. Enterprise hosts
  cannot answer "which step is in flight / done / failed".
- Fix (M3): new `agent/task.py` with `TaskStatus`, `TaskStep`
  (id, title, dependencies, status, retry policy), `TaskPlan` (task_id,
  goal, steps, revision, timestamp, correlation_id), atomic transitions +
  terminal-state protection, `CompletionPolicy`, `ReplanningPolicy`.
- Regression tests: contract tests on transitions (valid/invalid, terminal),
  completion validation (done only when steps done + no pending + no
  approval), replanning bound/cycle detection.

### R-2 (P1) No execution journal
- File: none exists. `replay/` records events; `conversation/store.py`
  persists history.
- Evidence: `replay/checkpoint.py` + `replay/recorder.py` only; no
  task/step/journal primitive.
- Root cause: durable execution was built as conversation persistence +
  confirmation checkpoint; no journal layer.
- Impact: an interruption between turns leaves no per-step record; recovery
  cannot distinguish retry/resume/replay/recovery (Part 2.6/5.x); no
  correlation id across steps for audit/observability.
- Fix (M4): `agent/journal.py` — append-only, schema-versioned, redacted,
  sequence+correlation entries (`task.created`, `task.plan_created`,
  `step.started`, `tool.requested`, `tool.completed`, `step.completed`,
  `recovery.started`, `task.completed`); `InMemoryJournal` +
  `JsonFileJournal` (atomic). Wired at loop boundaries + tool dispatch.
- Regression tests: journal ordering/atomicity/schema validation, redaction
  of secrets, resume does not re-run completed steps.

### R-3 (P1) Package-level cycles rest on deferred imports
- File: `agent/agent.py` -> `replay.recorder`; `replay/checkpoint.py`
  defers `from kinetic_sdk.agent.agent import Agent`; `async_agent.py`
  defers `subagent.async_tool`; `subagent/*` imports `agent.async_agent`
  top-level.
- Evidence: import graph (see `dependency_graph.md` §3).
- Root cause: organic growth; cycles broken by function-local imports.
- Impact: future "clean up" to top-level imports would create import-time
  cycles; no test today guards the current safer ordering.
- Fix (M2, low-touch): add an import-smoke regression test that imports every
  `kinetic_sdk.agent.*` and `kinetic_sdk.replay.*` / `subagent.*` module
  top-level in one process and asserts it completes (guards the deferred-
  import invariant). No refactor.
- Regression test: `tests/test_import_smoke.py`.

### R-4 (P1) `AsyncAgent` missing adaptive effort (PAR-1)
- File: `agent/async_agent.py` `__init__` + `_run_loop` + `_call_llm`.
- Evidence: sync has `effort_policy` + forwards `reasoning_effort`; async has
  neither (see `sync_async_parity.md` PAR-1).
- Root cause: effort was added to the sync loop only.
- Impact: parity divergence; async hosts cannot use adaptive effort.
- Fix (M2): add `effort_policy` to `AsyncAgent`, compute/pass effort in
  `_run_loop`/`_call_llm`, forward `reasoning_effort` when `_supports_effort`.
- Regression test: parity scenario with a fixed `AdaptiveEffortPolicy` and a
  recording client asserting the same `reasoning_effort` per turn on both
  runtimes.

### R-5 (P1) Permission rejections are only implicitly never-retried
- File: `agent/agent.py` `_retry_transient_tool`; `tool/base.py`
  `ToolFailureCategory`.
- Evidence: retry guard is `result.failure_category is TRANSIENT`; denials from
  permission policy produce plain-error `ToolResult` (no category) so they are
  not retried — but nothing classifies "permission rejection" explicitly.
- Root cause: implicit, not contractual.
- Impact: a tool that returns `TRANSIENT` for a permission-style failure
  would be retried incorrectly; no single recovery taxonomy.
- Fix (M4): `agent/recovery.py` `RecoveryCategory` + explicit mapping; a
  permission denial is `PERMISSION_REJECTION` (never retried, audited), a
  provider timeout is `PERMANENT`/`TRANSIENT` per `llm/errors` retryability.
- Regression test: recovery-policy unit test + loop test that a denied call
  is executed exactly once.

## P2 — maintainability

### R-6 (P2) No cross-module correlation ids (task/step/attempt)
- File: `agent/agent.py` `_emit` (run_id only); `observability/logger.py`.
- Evidence: events/traces correlate by `run_id`; no task_id/step_id/attempt_id.
- Fix (M5): when a `TaskPlan` is active, `_emit` augments payloads with
  `task_id`/`step_id`; journal entries carry the same correlation.
- Regression: observability correlation test asserting payload fields.

### R-7 (P2) Runtime-checkpoint payload has no independent version
- File: `replay/checkpoint.py` (payload `{"agent": {...}}`), `agent/checkpoint.py`.
- Evidence: `REPLAY_SCHEMA_VERSION` versions the whole replay file, not the
  runtime payload; `restore_checkpoint_runtime_state` would silently ignore
  unknown keys and `KeyError`/fail on renamed ones.
- Fix (M4): add `runtime_version` field to the `replay.checkpoint` event +
  a validation constant; reject mismatches at restore.
- Regression: corrupt/unknown-version runtime payload raises.

### R-8 (P2) Idempotency keys not deduped at the agent
- File: `agent/orchestrator.py` (`idempotency_key`), `agent/agent.py`
  `_invoke_tool`.
- Evidence: key is injected as a kwarg when the tool accepts it; no agent-side
  record of keys already attempted; at-least-once semantics for non-idempotent
  tools undocumented.
- Fix (M4): `agent/ids.py` identities + journal `tool.requested/attempt_id`
  records; document exactly-once-effect-at-boundary vs at-least-once for
  plain tools (no exactly-once claim).
- Regression: journal attempt_id stability + no duplicate key for same attempt.

### R-9 (P2) `settings.py` top-level imports `agent.agent`
- File: `agent/settings.py` line `from kinetic_sdk.agent.agent import Agent`.
- Evidence: import graph.
- Fix: leave as-is (no cycle), but document; optionally defer. Not blocking.

## P3 — future enhancement

- **R-10** Generalised mid-run resume for arbitrary interruption (beyond
  confirmation): plan as `ExecutionJournal` + step-level resume in a later PR;
  this PR ships the journal primitives only.
- **R-11** Server/control-plane integration (multi-conversation store,
  distributed recovery, tenant control plane): explicitly out of scope here
  per Part 11.
- **R-12** Metrics aggregation / dashboard / online judge: out of scope.

## Classification of this PR's fixes (final)

| Finding | Classification expected at end of PR |
|---|---|
| R-1 | FIXED + TESTED |
| R-2 | FIXED + TESTED |
| R-3 | FIXED + TESTED (import smoke regression) |
| R-4 | FIXED + TESTED |
| R-5 | FIXED + TESTED |
| R-6 | FIXED + TESTED (correlation fields) |
| R-7 | FIXED + TESTED |
| R-8 | FIXED + TESTED (identities + journal) |
| R-9 | DEFERRED (documented; low risk) |
| R-10/11/12 | DEFERRED (roadmap) |