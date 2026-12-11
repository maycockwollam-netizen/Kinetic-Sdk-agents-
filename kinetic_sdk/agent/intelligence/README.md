# KINETIC Agent Intelligence Engine (PR #191)

Reader for `kinetic_sdk/agent/intelligence/`.

## What problem it solves
The Agent Core executes tasks but had no explicit model of **intent, reasoning,
decisions, strategy, uncertainty, or self-correction**. These six capabilities
were implicit/scattered. This package adds them as a coordinated, advisory
layer that makes the agent's understanding and choices explicit, testable and
auditable.

## What it is responsible for
- Goal Understanding (`goal.py`): parse a task into a validated `Goal`
  (main goal, constraints, criteria, assumptions) + a list of problems.
- Reasoning Orchestration (`reasoning.py`): pick a reasoning strategy, split
  into dependent steps, decide LLM-vs-deterministic, stop when enough.
- Decision Making (`decision.py`): evaluate options against criteria → an
  explainable, approval-classified result.
- Dynamic Strategy (`strategy.py`): select/adapt an execution strategy with
  anti-oscillation + transition budget.
- Uncertainty Handling (`uncertainty.py`): category + confidence assessment
  and a resolution-aware action.
- Reflection & Self-Correction (`reflection.py`): turn failure signals into
  bounded, policy-friendly correction proposals.
- Unified Orchestration (`orchestration.py`): compose all six over ONE shared
  `IntelligenceContext`, emit intelligence events, and produce a trace.

## What it is NOT responsible for
- Executing tools, granting permissions, enforcing security/approval,
  running the task loop, recovery or session. Agent Core owns those. This
  package only *proposes*; anything actionable goes back through Agent Core's
  existing controls (permission, verification, planning/replanning).

## Input / Output
- Input: a task string (+ optional tool schemas, decision options, failure
  signals, a shared `IntelligenceContext` with budgets/deadline/cancellation).
- Output: `IntelligenceResult` (goal, reasoning, decision, strategy,
  reflection, corrections, status, trace) + emitted `intelligence.*` events.

## Public API
Import via `kinetic_sdk.agent` (curated re-exports) or
`kinetic_sdk.agent.intelligence`. Key entry: `IntelligenceOrchestrator.run(...)`
and `intelligence_goal_brief(result)` for the Agent-loop integration seam.

## How the Agent loop uses it
Opt-in `Agent(..., intelligence=IntelligenceOrchestrator())`. Before each new
task it runs the pipeline, prepends a goal brief to the conversation and
attaches `agent.intelligence_result`.

## Dependencies
- `kinetic_sdk.agent.intelligence.context` — `IntelligenceContext`/budget.
- stdlib only otherwise (permits `agent.task`/`agent.llm` reuse by callers).
- No `asyncio`/`threading`; pure and runtime-agnostic.

## Flow
Run `IntelligenceOrchestrator.run` → goal → uncertainty → reasoning → decision
→ strategy → (optionally) reflection on failure signals → `IntelligenceResult`.

## Testing
`tests/test_intelligence_goal.py`, `test_intelligence_engines.py`,
`test_intelligence_orchestration.py`, `test_intelligence_behavioral.py`,
`test_intelligence_agent_parity.py`.

## Limitations
- Heuristic (deterministic) analysis; LLM-assist is opt-in and fail-open.
- Confidence is never treated as a calibrated probability.
- Advisory only — it cannot bypass Agent Core security/verification.