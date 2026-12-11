# Enterprise Agent Core — Dependency Graph (M1 audit)

Evidence generated with an AST-based import walk over `kinetic_sdk/` at
baseline `42a12de` plus targeted greps for deferred imports.

## 1. Dependency direction (who depends on Agent Core)

```
kinetic_sdk.agent  (Agent Engine)
    ▲          ▲          ▲          ▲          ▲          ▲
    │          │          │          │          │          │
  replay      subagent   server      cli        eval      workflow(s)
  (checkpoint, session)  (app)     (TUI/CLI)  (EvalRunner)  (composition)
```

Every consumer imports the **runtime driver classes** (`agent.agent.Agent`,
`agent.async_agent.AsyncAgent`), never `agent.orchestrator`/`execution`/
`gating`/`checkpoint` (the shared pure modules). The pure modules are leaf-ish
and re-exported only through `agent/__init__.py`.

## 2. In-package dependency edges (Agent Engine)

`agent/agent.py` imports (top-level):
`agent.budget`, `agent.checkpoint`, `agent.classifier`, `agent.effort`,
`agent.execution`, `agent.gating`, `agent.memory_wiring` (4),
`agent.modes`, `agent.orchestrator`, `agent.planning`, `agent.result`,
`agent.structured`, `agent.stuck_detector`, `agent.verification` (2),
plus boundary modules: `context`, `conversation.state`, `conversation.store`,
`event.bus`, `hooks.base`, `hooks.registry`, `llm.client`, `llm.usage`,
`memory.*`, `observability.logger`, `replay.checkpoint`, `replay.recorder`,
`security.*`, `tool.base`, `tool.validation`, `verify`.

`agent/async_agent.py` imports (top-level): same set PLUS
`agent.agent` (for `_SyncClassifierBridge` typing and `Agent` reuse) and
`llm.async_client`. It imports `subagent.async_tool`/`subagent.tool` **only
inside `_adopt_delegate`** (deferred).

The shared pure modules do NOT import the runtime drivers:
`orchestrator.py`, `execution.py`, `gating.py`, `checkpoint.py`,
`verification.py`, `memory_wiring.py`, `effort.py`, `budget.py`,
`result.py`, `structured.py`, `decision.py` — none import `agent.agent` or
`agent.async_agent`. They type-check against the drivers via `TYPE_CHECKING`
imports only. This is the ADR-0001 dependency-inversion win: **the pure
logic layer depends on nothing runtime-specific**.

## 3. Circular dependencies — proof or absence

**Conclusion: no import-time circular dependency executes.** Two package-level
cycles exist structurally and are broken by **deferred imports**:

1. `agent.agent → replay.recorder/checkpoint → agent.agent`
   - `agent/agent.py` top-level `from kinetic_sdk.replay.checkpoint import
     PendingConfirmationError`.
   - `replay/checkpoint.py` has `from kinetic_sdk.agent.agent import Agent`
     inside `CheckpointManager.resume` (line ~94) and `resume_async` (line
     ~122); `replay/session.py` defers it too (line ~91).
   - Execution path proof: `import kinetic_sdk.agent.agent` completes without
     importing `replay.checkpoint` bodies that re-enter `agent.agent` at import
     time. Verified by `compileall`/import smoke (see quality gates).

2. `agent.async_agent ↔ subagent`
   - `subagent/async_delegation.py`, `async_orchestrator.py`, `async_pool.py`
     import `agent.async_agent` top-level.
   - `agent/async_agent.py` imports `subagent.async_tool` + `subagent.tool`
     ONLY inside `_adopt_delegate` (deferred) to auto-upgrade a sync delegate.
   - Same for `agent.agent ↔ subagent`: `subagent/delegation.py` imports
     `agent.agent` top-level; `agent/agent.py` never imports subagent at
     top-level (grep shows subagent appears only in comments + deferred async
     method).

**Severity assessment:** the cycles are real architectural coupling but are
deliberate and safe as implemented (deferred imports). They make a future
`Agent` re-export of `subagent` types risky (would flip them into import-time
cycles). Documented here so nobody "simplifies" them into top-level imports.

## 4. Hidden dependencies

- `agent.agent` → `replay.checkpoint.PendingConfirmationError`: the loop's
  durable-pause flow depends on a class defined in `replay`; the dependency is
  not visible from the module name (`agent` importing `replay` is surprising).
- `agent.async_agent` → `subagent` via `_adopt_delegate`: the async runtime
  silently upgrades sync delegate tools; a hidden behavioural dependency.
- `agent/__init__.py` re-exports `AnswerNotVerifiedError` (defined in
  `agent/agent.py`) — public name lives in a driver module.
- `agent.settings.create()` → `llm.registry.LLMRegistry.routed` — settings
  silently requires a registry; not visible at the dataclass surface.

## 5. Cross-module internal-state mutation

| Mutation | Mutator | Target owner | Contract? |
|---|---|---|---|
| `agent._run_id`, `mode`, `_sticky_max`, `_pending_confirmation`, … | `agent.checkpoint.restore_checkpoint_runtime_state` | `Agent` (private fields) | yes — the module owns the serialisation format |
| `agent.state` swap on compaction | `Agent._maybe_compact_context` | `ConversationState` owner: agent | yes (manager returns new state, agent swaps) |
| `agent._pending_confirmation` + `_pending_remaining_calls` | `agent._prepare_call` | `Agent` | yes — direct, same class |
| memory `add`/`clear` | `agent.memory_wiring` | `MemoryProvider` | yes — through public provider API, fail-soft |
| `_run` recording | `ReplayRecorder.handle` via bus subscription | `ReplayStore` | yes — through `store.save` |

No module mutates another module's state **outside its public API** except the
documented `checkpoint` module (which the agent explicitly delegates to).

## 6. Duplicate services / lifecycle logic

- **Duplicated lifecycle logic (historical)**: the sync and async loops
  previously held byte-identical helpers; ADR-0001 extracted them into
  `orchestrator.py`. Residual duplication: the loops themselves (the `while
  iteration < max_iterations` orchestration skeleton) are still written twice
  in `agent.py` and `async_agent.py` — accepted by design (different runtimes)
  but the *decision* logic inside them is shared.
- **Duplicate idempotency derivation**: `accepts_idempotency_key` /
  `needs_idempotency_key` / `idempotency_key` exist ONCE in `orchestrator.py`.
  No provider-side idempotency registry exists (see `recovery_analysis.md`).
- **No duplicate execution engine / permission engine** — single `execution.py`
  and `security/` used by both runtimes.

## 7. Tight coupling / unnecessary wrappers

- `SimpleTruncateContextManager` default wired at construction on both agents
  (one place each) — acceptable.
- The thin delegating methods on `Agent` (`_assistant_content`,
  `_format_tool_output`, `_preview`, `_tool_timeout`, …) are one-line
  delegators kept for internal-caller compatibility — they are **not**
  unnecessary wrappers because both loops + tests call them. Removing them
  would be a larger blast radius than keeping them.

## 8. Dependency-direction violations

- `agent.agent → context.injection.InjectionGuard`: agent depends on a
  security helper (structural-fencing) from `context` — acceptable layering
  (`context` is below `agent`).
- `agent.* → verify`: the `verify` package sits at `kinetic_sdk/verify` and is
  imported by `agent.orchestrator` + `agent.verification`. Direction is
  leafward, fine.
- No module under `agent/` imports `server`/`cli`/`eval` (the app layer) —
  dependency direction is clean.

## 9. Finding summary (see `risk_register.md` for details)

- R-1 (P1): task/step lifecycle state machine absent (no `TaskStatus`).
- R-2 (P1): execution journal absent (recovery cannot distinguish
  retry/resume/replay/recovery durably).
- R-3 (P1): package-level cycles `agent ↔ replay` and `agent ↔ subagent` rely
  on deferred imports; no regression test pins the import-time safety.
- R-4 (P1): `AsyncAgent` lacks adaptive `effort_policy` (PAR-1).
- R-5 (P2): `settings.py` imports `agent.agent` top-level (fine today, but
  makes `agent` package init heavier); low risk.
- R-6 (P3): no explicit "task" object to carry cross-module correlation ids
  (task_id/step_id/attempt_id) through observability/audit.