# 00 — Baseline audit (PR #191, M0)

- Baseline: `4eee4c3` (origin/main, PRs #189 + #190 verified merged: task
  lifecycle, journal/recovery, Sqlite stores, ownership, idempotency).
- Baseline tests: 2153 passed / 11 skipped / 13 deselected.

## What exists (verified) that the Intelligence Engine must build on / reuse
- Agent Core loop (`agent/agent.py`, `agent/async_agent.py`) — task planning
  (`TaskPlan`/`TaskStep`/`TaskStatus`), `CompletionPolicy`, `ReplanningPolicy`
  (#189).
- LLM Engine (`llm/`) — `LLMClient`/`AsyncLLMClient`, `LiteLLMClient`, error
  taxonomy, `ResilientLLMClient`, `IntelligentRouter`, `StructuredDecision`
  (#182-#185).
- Reliability (#190) — `SqliteJournal`, `SqliteCheckpointStore`,
  `ToolExecutionRegistry`, `TaskOwnershipRegistry`, `ReliabilityRuntime`,
  `recovery_decision`.
- Governance (`llm/governance/`), Observability (`llm/observability/`,
  `observability/`), Evaluation (`llm/evaluation/`), Subagents, Memory.
- `verifier.py`, `verification.py` (answer verification / evidence), `effort.py`
  (adaptive reasoning effort), `stuck_detector.py`, `decision.py`
  (`StructuredDecision` closed-question model decisions).

## What is MISSING (the Intelligence gaps that M1–M7 close)
| Gap | Evidence |
|---|---|
| No explicit **goal model** separate from the task's `Plan` | `agent/task.py` has `Plan`/`TaskPlan` (steps), no Goal/Constraint/Criterion model |
| No **uncertainty** model; confidence is only implicit | `verifier.py` uses `VerificationEvidence`; no UncertaintyCategory/ConfidenceAssessment |
| No **decision** model/explainability | decisions are the loop's implicit control flow; `decision.py` is a closed-question helper, not a decision record |
| No **strategy selection/adaptation** | loop uses FLASH/MAX + `ReplanningPolicy`; no `ExecutionStrategy`/transition history |
| **Reflection is heuristic** | `reflection_on_error` injects a static nudge; `verification.py` correction rounds; no ReflectionResult/CorrectionDecision |
| No orchestration across these | six capabilities exist piecemeal or not at all; no shared IntelligenceContext |

## Scope
PR #191 adds an `agent/intelligence/` subsystem (goal understanding, reasoning
orchestration, decision, strategy, uncertainty, reflection) + a unified
orchestrator, integrated opt-in into the Agent loop. It is an **advisory /
coordination layer**: Agent Core still owns task lifecycle, execution,
permission, recovery, session.

## See also
`01-current-architecture.md` .. `09-risk-register.md`.