# 01 — Current architecture (M0)

## Key modules on the baseline (`4eee4c3`)

- `agent/agent.py`, `agent/async_agent.py`: two runtime drivers; shared pure
  helpers in `orchestrator.py`, `execution.py`, `gating.py`, `checkpoint.py`,
  `verification.py`, `memory_wiring.py` (ADR-0001 pattern).
- `agent/task.py`: `TaskPlan`/`TaskStep`/`TaskStatus`, `CompletionPolicy`,
  `ReplanningPolicy`, `StaticTaskPlanner` (#189).
- `agent/planning.py`: legacy `Plan` + `PlanStrategy`.
- `agent/recovery.py`: `RecoveryCategory`, `RecoveryDecision`,
  `recovery_decision` (#190).
- `agent/journal.py`: `SqliteJournal`/`JsonFileJournal`/`InMemoryJournal`,
  `JournalRecorder`, `incomplete_history` (#189+#190).
- `agent/checkpoint_store.py`: `CheckpointRecord`/`CheckpointStore` (#190).
- `agent/execution_idempotency.py`: `ToolExecutionRegistry` (#190).
- `agent/concurrency.py`: `TaskOwnershipRegistry` (#190).
- `agent/runtime.py`: `ReliabilityRuntime` (#190).
- `agent/decision.py`: `StructuredDecision` (coerced closed questions).
- `agent/verifier.py` + `verification.py`: answer verification / evidence.
- `agent/effort.py`: `EffortPolicy`/`AdaptiveEffortPolicy` (per-turn
  reasoning-effort).
- `agent/stuck_detector.py`: repeated-(tool,args,result) detection.
- `llm/`: client, errors, capabilities, resilience, routing, governance,
  observability, evaluation.
- `verify/`: `VerificationEvidence`, `verification_schema`.

## Loop orchestration today (single-driver control flow)
```
run(task) -> classify (FLASH/MAX) -> [planner -> Plan] -> loop:
   maybe_compact -> _call_llm (tools) -> tool executions -> verify/complete
mid-loop: FLASH->MAX escalate; stuck-detector stop; reflection_on_error nudge;
budget stop; cancellation; context compaction; memory recall/store.
```

## What "intelligence" today is implicit / scattered
- **Goal**: folded into the user message; `Plan.goal`/`TaskPlan.goal` from the
  planner. No constraint/criterion/ambiguity/contradiction analysis.
- **Reasoning**: the LLM turn; `effort` policy; verification correction rounds;
  no reasoning-step orchestration/trace.
- **Decision**: the model's tool calls; `StructuredDecision` for closed
  questions; permission gating.
- **Strategy**: FLASH/MAX + escalate; `ReplanningPolicy` bounds; no
  strategy-candidate selection or transition history.
- **Uncertainty**: `VerificationEvidence` (changed_files/commands/tests) and
  `verification_problems`; no UncertaintyCategory/ConfidenceAssessment.
- **Reflection**: `reflection_on_error` static nudge; verifier correction;
  stuck-detector; no ReflectionResult/CorrectionDecision lifecycle.

## Integration seam chosen for PR #191
An `agent/intelligence/` subsystem with six engines + a unified orchestrator,
used by the loop as an **opt-in advisory layer**:
- before the loop: goal understanding (+ uncertainty) produces a task brief and
  a strategy seed;
- during the loop: a reflection engine consumes tool-failure / stuck / distrust
  signals and proposes bounded corrections;
- attaches an `IntelligenceResult` (trace) to the agent for observability.

Agent Core execution/permission/recovery/session remain untouched.