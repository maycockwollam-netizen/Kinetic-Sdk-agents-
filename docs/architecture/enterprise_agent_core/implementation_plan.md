# Enterprise Agent Core — Implementation Plan (M1 review gate → M2..M6)

## 1. M1 review-gate summary

- **Baseline**: `42a12de`, branch `feat/enterprise-agent-core-foundation`.
- **Baseline tests**: 2072 passed, 11 skipped, 13 deselected (integration,
  need a real LLM key). One environment-blocked test
  (`test_slash_trace_after_run`, needs `[ui]` `textual`) resolved by
  installing `[ui]`; recorded as ENVIRONMENT BLOCKED then fixed by env.
- **Audit docs** (this directory): architecture_map, dependency_graph,
  execution_lifecycle, module_ownership, sync_async_parity, recovery_analysis,
  contract_inventory, risk_register. They reflect the actual code, with file
  paths, class/function, evidence, severity, root cause, impact, fix, and
  required regression tests.
- **Findings**: 0 P0, 5 P1 (R-1 task lifecycle, R-2 journal, R-3 import
  cycles, R-4 async effort, R-5 recovery taxonomy), 4 P2 (R-6 correlation,
  R-7 checkpoint version, R-8 idempotency/identities, R-9 settings import),
  P3 roadmap items.
- **Architecture change decision**: the proposed architecture (explicit
  task/step lifecycle + journal + recovery taxonomy + async effort) does NOT
  invalidate the existing ADR-0001 shared-orchestrator design; it layers on
  top of it. No migration of the two-driver model.

## 2. Public API impact

- **No breaking changes.** All new capabilities are opt-in:
  - `Agent.__init__` / `AsyncAgent.__init__` gain optional parameters
    (`task_planner`, `journal`, `completion_policy`, `replanning_policy` —
    defaults preserve current behaviour).
  - `TaskPlan`/`TaskStatus`/`TaskStep`/`CompletionPolicy`/`ReplanningPolicy`
    are NEW exports from `kinetic_sdk.agent` (additive).
  - `ExecutionJournal`/`JournalEntry`/`RecoveryCategory`/identities are NEW
    exports (additive).
  - `AsyncAgent` gains `effort_policy` (mirrors sync).
- Existing imports, event payloads (all additive fields), hook signatures,
  tool interfaces and checkpoint formats remain valid.

## 3. Migration risk

- Low. New modules are runtime-agnostic and do not touch `Agent.run` control
  flow unless a task planner/journal is actively configured.
- The one behaviour-preserving change to the existing loop: transient-retry /
  permission-denial classification moves behind `agent/recovery.py` pure
  helpers — semantics unchanged, code relocated to one owner.

## 4. Implementation scope by milestone

| Milestone | Work | Modules | Tests |
|---|---|---|---|
| M2 | Shared contracts (task context, execution request/result), async effort parity, import-smoke regression | `agent/task.py`, `agent/async_agent.py`, `tests/test_import_smoke.py` | unit + parity |
| M3 | Task/step lifecycle state machine, plan validation, completion validation, replanning with limits | `agent/task.py`, `agent/planning.py` (backward-compat adapter), loop wiring (opt-in), `tests/test_task_lifecycle.py` | unit + contract |
| M4 | Execution journal, identities, recovery taxonomy, checkpoint runtime version | `agent/journal.py`, `agent/ids.py`, `agent/recovery.py`, `agent/checkpoint.py`, `replay/checkpoint.py`, `tests/test_execution_journal.py`, `tests/test_recovery_policy.py` | unit + integration |
| M5 | Observability correlation (task_id/step_id/attempt_id on events when active) | `agent/agent.py`/`async_agent.py` `_emit`, `tests/test_observability_correlation.py` | contract |
| M6 | Sync/async contract suite (shared scenarios replayed against both runtimes), failure injection, concurrency | `tests/test_agent_contract.py` | contract + failure + concurrency |

## 5. Explicit non-goals (Part 11)

No distributed microservices, multi-tenant control plane, distributed DB,
Kubernetes orchestration, SSO, distributed rate limiter, online judge,
dashboard, or ML ranking. Extension points only (documented).

## 6. Quality gates checklist (Part 10)

1. unit tests → 2. contract tests → 3. integration tests (deselected; run
   explicitly where a real key is available, else recorded NOT RUN) →
   4. full suite → 5. ruff → 6. mypy → 7. compileall → 8. import smoke →
   9. circular imports → 10. public API compat → 11. secret redaction →
   12. async cleanup → 13. git diff review.

## 7. Final classification target

R-1..R-8 FIXED + TESTED; R-9 DEFERRED; R-10..R-12 DEFERRED. No
"PRODUCTION READY"/"ENTERPRISE READY" claims without evidence.