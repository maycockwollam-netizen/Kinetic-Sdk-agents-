# ADR-0001 — Shared Agent Orchestrator: runtime-agnostic orchestration core

- Status: Accepted (Milestone 1 of the architecture upgrade)
- Date: 2026-12-08
- In scope: `kinetic_sdk/agent/` (sync `Agent`, async `AsyncAgent`)

## Context

`agent/agent.py` (~102 KB) and `agent/async_agent.py` (~83 KB) each implement
the full agent loop. A deep audit found a set of orchestration helpers that
are **byte-identical** (same docstring, same body) in both classes:

- `_assistant_content` — build the Anthropic-shaped assistant message
- `_format_tool_output` / `_tool_output_for_state` / `_preview` — tool output
  serialisation + structural fencin
- `_system_prompt_append` — collect request-local system-prompt additions
- `_accepts_idempotency_key` / `_needs_idempotency_key` / `_idempotency_key` —
  idempotency-key derivation for write/destructive tools
- `_first_user_message` — most recent user text message

Beyond duplication, the audit found **sync/async parity gaps** (behaviour the
sync agent has that the async agent does not):

1. `AsyncAgent` lacks `last_result` / `_build_result` (`AgentResult`).
2. `AsyncAgent` lacks `consecutive_tool_error_guidance` +
   `_maybe_inject_tool_error_guidance` → sync emits `agent.tool_error_guidance`,
   async never does.
3. `AsyncAgent` lacks the `verify` run parameter + `verification_required`
   constructor parameter + `_effective_verify` / `verification_evidence` →
   sync emits `agent.verification_unverified`, async never does.

## Decision

### 1. Extract a shared pure orchestration module

Create `kinetic_sdk/agent/orchestrator.py`: a **runtime-agnostic** module of
pure functions that both `Agent` and `AsyncAgent` delegate to. The module:

- holds NO runtime coupling (no `asyncio`, no `threading`, no global mutable
  state);
- is fully deterministic and directly unit-testable;
- is the single source of truth for the duplicated helpers listed above, plus:
  - `budget_check(run_budget)` → `(details, stop_text)` for graceful
    budget-exhaustion stops;
  - `verification_problems(evidence)` — evidence-gap analysis shared by the
    verification loop.

Both classes keep their (thin) methods so the public method surface — and any
code that calls `agent._assistant_content(...)` etc. internally — is unchanged.
The methods now delegate to the shared functions.

### 2. Close the async parity gaps

Bring `AsyncAgent` to behavioural parity on the three gaps above:

- add `last_result: AgentResult | None` + `_build_result()` + wire into
  success/error paths of `_run_with_guard`;
- add `consecutive_tool_error_guidance` constructor param +
  `_maybe_inject_tool_error_guidance()` (async, emits through the async emit
  path) and wire into `_run_loop` after tool execution;
- add `verification_required` constructor param + `verify` run parameter +
  `_effective_verify` / `verification_evidence` and the
  `_check_structured` verification branch + `agent.verification_unverified`
  emission.

Defaults preserve current behaviour (all new options opt-in with the same
defaults as the sync agent, so no existing async caller changes).

### 3. Non-goals (this ADR)

- No rewrite of `Agent.run()` / `AsyncAgent.run()` control flow.
- No forcing sync code through an event loop, and no making the async runtime
  a wrapper around the sync runtime.
- No new event system — the existing `EventBus` (sync + async publish,
  wildcard, subscriber isolation) stays.
- No wire-up of `provider/`+`routing/` into the loop (that layer already
  chooses models above the agent; changing it is a separate decision).

## Consequences

- Duplicated orchestration logic lives in exactly one place → guaranteed
  sync/async parity for those helpers by construction.
- Existing public API is preserved; all added async parameters default to the
  sync-identical behaviour.
- The parity contract in `tests/test_agent_async_parity.py` is extended with
  the newly-equal surfaces (verification, tool-error guidance, `last_result`).
- A new `tests/test_orchestrator_shared.py` pins the shared helpers directly.