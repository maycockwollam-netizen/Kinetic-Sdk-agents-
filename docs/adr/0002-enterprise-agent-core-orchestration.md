# ADR-0002 — Enterprise Agent Core orchestration (task lifecycle, journal, recovery)

- Status: Accepted (PR #189, M2-M5)
- Date: 2026-12-11
- In scope: `kinetic_sdk/agent/` (new modules + sync/async loop wiring)

## Context

M1 audit (``docs/architecture/enterprise_agent_core/``) confirmed the Agent
Core already has a clean two-driver + shared-pure-helpers architecture
(ADR-0001). Four gaps blocked "orchestration-ready" semantics:

1. **No task/step lifecycle** — `Plan` was `goal + steps: tuple[str]`; there
   was no step status, dependency, revision, completion validation or
   replanning bound.
2. **No execution journal** — recovery could not distinguish retry / resume /
   replay / recovery, and there was no durable per-step record.
3. **Recovery was implicit** — retry happened only for `TRANSIENT` tool
   failures; permission rejection / cancellation / checkpoint corruption had
   no explicit strategy.
4. **One confirmed sync/async divergence** — `AsyncAgent` lacked the adaptive
   reasoning-effort policy that the sync agent already had (PAR-1).

## Decision

Introduce four **pure, runtime-agnostic** modules under `agent/` (same
ADR-0001 pattern: no `asyncio`/`threading`, immutable state, directly
unit-testable), and wire them into BOTH loops via opt-in constructor flags so
existing callers are untouched.

1. **`agent/task.py`** — `TaskStatus`/`StepStatus`, `TaskStep`, `TaskPlan`
   (immutable, atomic validated transitions with terminal-state protection),
   `CompletionPolicy` (a task is not done because the LLM says so: steps done,
   no pending executions, no outstanding approval), `ReplanningPolicy`
   (max revisions, deadline, cycle detection), `StaticTaskPlanner` +
   `task_plan_from_plan` (backward-compatible with the legacy `Plan`).
2. **`agent/journal.py`** — schema-versioned, append-only, sequence-ordered,
   redacted `ExecutionJournal` (`InMemoryJournal`, `JsonFileJournal`), with a
   `JournalRecorder` emitting the M4 marker set.
3. **`agent/recovery.py`** — `RecoveryCategory` + one strategy table;
   permission rejection is never retried, cancellation is never resumed
   blindly, checkpoint corruption aborts, unknown failures never default to
   retry.
4. **`agent/ids.py`** — request/task/step/attempt/tool-execution identities.

Loop wiring (opt-in): `Agent`/`AsyncAgent` gain `journal`, `task_planner`,
`completion_policy`, `max_completion_retries`, `replanning_policy` (and
`effort_policy` for the async class, closing PAR-1). When configured the loops
emit `task.*` events, append journal markers at tool boundaries + run terminal
paths, drive step transitions from finished tool calls, and validate
completion at the final-answer boundary. When `task_plan` is active every
event carries the stable `task_id` (M5 correlation).

Non-goals (consistent with implementation_plan.md): no rewrite of run control
flow, no forcing one runtime through the other, no server/control-plane
features, no distributed anything.

## Consequences

- Sync/async parity extended (parity contract now covers task planning,
  completion, journal and effort forwarding).
- New public names are additive re-exports of `kinetic_sdk.agent`.
- Architecture baseline (`tests/data/architecture_baseline.json`) regenerated:
  only 2 new cross-engine-internal imports (`agent.journal`/`agent.recovery`
  -> `security.redact`) for redaction, 0 new cycles.
- A task that ends "completed" with steps left uncompleted is recorded as
  FAILED, never a false `completed`.