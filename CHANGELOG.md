# Changelog

All notable changes to `kinetic-agent-sdk`. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- **Agent Core — Unified Execution & Enterprise Integration Hardening** —
  Wires the previously advisory engine modules into the real execution loop
  (no new milestone / no new orchestration framework):
  - `engine_integration` — shared, runtime-agnostic contracts used by BOTH the
    sync Agent and the AsyncAgent (eliminates sync/async drift): unified
    Enterprise Security at the tool boundary, autonomy / multi-agent stages,
    and automatic, bounded execution feedback.
  - **P0 Enterprise Security**: `Agent`/`AsyncAgent` now enforce
    `EnterpriseSecurity` at the tool boundary (deny-by-default on BOTH the
    legacy permission policy and the unified gate). New opt-in
    `security*` constructor params; fail-closed on missing SecurityContext,
    missing tenant, cross-tenant, unknown resource / unknown principal /
    policy error; child-agent principals can never exceed their parent's
    capabilities. Audit reasons are secret-redacted.
  - **P1 Autonomy**: a configured `AutonomyOrchestrator` is actually invoked
    at run start and after every tool round (advisory, fail-soft, emits
    `agent.autonomy_ran`).
  - **P1 Multi-Agent**: a configured `MultiAgentOrchestrator` is actually
    invoked at run start (advisory coordination metadata only; emits
    `agent.multi_agent_started`).
  - **P1 Execution feedback**: automatic, structured, bounded feedback to
    Execution Excellence on tool success / failure / timeout / retry,
    verification failure, and task terminal outcomes; bounded ring-buffer
    store (`execution_feedback_limit`), redacted, fail-soft.
  - **P1 Unified pipeline**: the intelligence goal brief is carried into
    planning input (`_planning_task`) so goal constraints become planning
    constraints; invariants documented and testable.
  - **P1/P2 Enterprise Platform**: `create_agent` propagates security +
    security context; `start()` can no longer fabricate READY after shutdown
    or a closed Operations runtime; `ready()` requires the ops runtime open.
  - **P2 Async Intelligence**: the sync intelligence / autonomy / multi-agent /
    feedback engines are bridged with `asyncio.to_thread` so they never block
    the async event loop.
  - **MCP** `MCPAdapter` fails closed (typed `not_configured` error) when no
    real MCP tool set is attached; dispatches real tools when configured.
    **A2A** adapter inbox is bounded (backpressure) with inbox authorization.
  - **Operations**: `Metrics` bounded cardinality (rejected names observable),
    `Alerting` bounded retention (dropped count observable).
  - Tests: `tests/test_agent_core_integration.py` (real execution path with
    controlled fake tools/engines). Docs:
    `docs/architecture/unified_execution_integration_hardening.md`.

### Changed
- `MCPAdapter.invoke(...)` no longer returns a fabricated `{"ok": True}` when
  unconfigured; it fails closed (typed `not_configured` error). Callers that
  relied on the simulated success must configure a real MCP tool set.
- `Metrics` / `Alerting` now enforce explicit cardinality / retention bounds.
- `architecture_baseline.json` regenerated for the new shared integration
  module (0 new cycles; additive cross-engine imports only).

- **Phase 3 — Enterprise Autonomous Agent Platform (PR #207-#210)** —
  `kinetic_sdk/agent/platform/` adds four advisory components: Enterprise
  Security (`enterprise_security/`, Principal/SecurityContext + deny-by-default
  policy + tenant guardrail + audit; policy failure denies), Observability &
  Operations (`operations/`, bounded metrics + health + diagnostics + alerting),
  Integration & Protocol (`integrations/`, MCP + A2A adapters with
  untrusted-external validation), and `AgentPlatform` (`platform/`, typed
  config + DI + deterministic lifecycle + profiles + ready()). Reuses existing
  permission/governance/MCP/observability. See
  `docs/architecture/enterprise_agent_platform/` + ADR-0009.
- **Phase 2 — Enterprise Multi-Agent System (PR #202-#206)** —
  `kinetic_sdk/agent/multi_agent/` adds five advisory engines over one system:
  Collaboration (#202, identity + shared context + conflict classification),
  Delegation (#203, policies + cycle detection + parent-child integrity),
  Communication (#204, typed envelopes + InMemory/SQLite buses, no exactly-once),
  Distributed Runtime (#205, worker lifecycle + monotonic lease fencing;
  in-process/single-host only), and Multi-Agent Evaluation (#206, deterministic
  metrics + honest single-vs-multi). `MultiAgentOrchestrator` composes them;
  `Agent`/`AsyncAgent` gain opt-in `multi_agent`. See
  `docs/architecture/multi_agent_system/` + ADR-0008.
- **Phase 1 — Advanced Agent Intelligence & Autonomy (PR #194-#201)** —
  `kinetic_sdk/agent/autonomy/` adds eight advisory engines over one shared
  `PhaseContext`: Memory Intelligence (#194, tiers + hybrid retrieval +
  retention, reuses `kinetic_sdk.memory`), Learning (#195, evidence-based
  strategy recommendations), Self-Evaluation (#196, PASSED..NOT_EVALUATED +
  regression), Knowledge Graph (#197, provenance + bounds), Task Management
  (#198, prioritise/progress/cancel/stale/blocked/budget), Predictive Decision
  (#199, weighted ranking + deterministic fallback), Skill Intelligence (#200,
  registry/selection/audit, never auto-trusts), Experience Optimization (#201,
  progress + redundant-call flagging). `AutonomyOrchestrator` composes them with
  selective activation + graceful degradation; `Agent`/`AsyncAgent` gain opt-in
  `autonomy`. See `docs/architecture/agent_intelligence_autonomy/` + ADR-0007.
- **Agent Execution Excellence Engine (PR #193)** —
  `kinetic_sdk/agent/execution_excellence/` unifies four advisory capabilities
  over one shared `ExecutionContext`: Adaptive Execution (strategies, bounded
  decisions, safe-retry), Execution Verification (independent,
  false-completion-proof), Intelligent Tool Orchestration (capability
  matching/selection/conflict — never bypasses permission/idempotency), and
  Advanced Context Intelligence (relevance/budgeting/compression/retrieval/
  preservation). `ExecExcellenceOrchestrator` composes them and enforces safety
  invariants; `Agent`/`AsyncAgent` gain opt-in `execution_excellence` and
  `offer_execution_feedback()`. See
  `docs/architecture/agent_execution_excellence/` + ADR-0006.

- **Advanced Planning & Task Decomposition Engine (PR #192)** —
  `kinetic_sdk/agent/planning_engine/` adds hierarchical decomposition (M1),
  a dependency-graph planner with cycle/missing/unreachable validation, topo
  order and critical path (M2), safe parallel-group suggestions (M3),
  constraint-aware planning (hard/soft, M4), deterministic plan optimization
  (M5), independent plan verification with `PlanReadiness` gates (M6), and
  partial dynamic replanning + `PlanningOrchestrator` and `AdvancedPlanner`
  (implementing the existing `TaskPlanner`, M7). Produces verified
  `TaskPlan`s; no second lifecycle/scheduler; replanning preserves completed
  steps and is bounded by `ReplanningPolicy`. See
  `docs/architecture/advanced_planning/`, ADR-0005 and the READER.
- **Agent Intelligence Engine (PR #191)** — `kinetic_sdk/agent/intelligence/`
  with six coordinated capabilities: Goal Understanding (`goal.py`), Reasoning
  Orchestration (`reasoning.py`), Decision Making (`decision.py`), Dynamic
  Strategy Selection (`strategy.py`), Uncertainty Handling (`uncertainty.py`)
  and Reflection & Self-Correction (`reflection.py`), unified by
  `IntelligenceOrchestrator` over one shared `IntelligenceContext`. Pure and
  runtime-agnostic; emits `intelligence.*` events with correlation ids;
  honouring budgets/deadline/cancellation. Opt-in `Agent(...,
  intelligence=...)` prepends a goal brief and attaches `intelligence_result`.
  See `docs/architecture/agent_intelligence/`, ADR-0004 and
  `kinetic_sdk/agent/intelligence/README.md`.
- **Enterprise durable execution runtime (PR #190)** — `agent/journal.py`
  gains `SqliteJournal` (WAL, transactional, `user_version` migrations,
  `quick_check` integrity, thread-safe InMemory); new `checkpoint_store.py`
  (versioned, integrity-checked `CheckpointRecord` + `SqliteCheckpointStore`),
  `execution_idempotency.py` (`SideEffectClass`,
  `ToolExecutionRegistry`), `concurrency.py` (`TaskOwnershipRegistry` leases)
  and `runtime.py` (`ReliabilityRuntime` with `shutdown()`). `Agent`/
  `AsyncAgent` gain opt-in `checkpoint_store`/`session_id`/
  `tool_execution_registry` wiring, a crash-resume `restore_task_plan()`,
  `close()` and `_maybe_write_task_checkpoint`. `recovery.py` now yields a
  `RecoveryDecision` (RESUMABLE/NEEDS_RECONCILIATION/NEEDS_APPROVAL/
  UNRECOVERABLE). Validated by real subprocess process-restart tests.
  See `docs/architecture/enterprise_runtime_reliability/` and
  `docs/adr/0003-durable-execution-runtime.md`.
- **Enterprise agent core orchestration (PR #189)** — new pure, runtime-agnostic
  `agent/` modules: `task.py` (`TaskPlan`/`TaskStep`/`TaskStatus` lifecycle with
  atomic validated transitions, `CompletionPolicy`, `ReplanningPolicy`,
  `StaticTaskPlanner`), `journal.py` (schema-versioned, redacted, append-only
  execution journal + `JournalRecorder`), `recovery.py` (one `RecoveryCategory`
  strategy table) and `ids.py` (request/task/step/attempt/tool-execution
  identities). Both `Agent` and `AsyncAgent` gain opt-in `journal`,
  `task_planner`, `completion_policy` and `replanning_policy` wiring; the async
  loop also gains the adaptive `effort_policy` (sync/async parity, PAR-1).
  See `docs/adr/0002-enterprise-agent-core-orchestration.md` and
  `docs/architecture/enterprise_agent_core/`.
- **Codebase mapping tool** — `CodebaseMapTool` builds a cached, AST-derived
  Python module import map, exposes direct and transitive impact queries, and
  keeps unparsable files visible so agents treat static-analysis gaps as unknown.
- **Todo planning tools** — `TodoWriteTool` and `TodoReadTool` give agents a
  focused, explicit scratchpad for non-trivial multi-step work. Todo lists
  enforce one active item, support in-memory or versioned atomic JSON storage,
  and include an offline runnable example.
- **Full replay debug sessions** — `ReplayDebugSession` adds UI-ready timeline
  entries/JSON, replay-valid snapshot forks, changed input/model/tool branch
  construction, position-by-position run diffs, and
  `DeterministicToolReplay` side-effect-free recorded tool doubles. Forking
  and deterministic tools reject normal redacted captures; callers must
  explicitly opt into protected raw snapshots.
- **Kubernetes workspace** — `KubernetesWorkspace` executes against an
  existing sidecar pod via injected, timeout-bound `kubectl` calls, providing
  the same workspace contract as Docker without a Kubernetes client dependency.
- **Agent server operations** — `AgentServer` now supports graceful in-flight
  request draining, structured request logs, operational health counters, and
  opt-in per-IP rate limiting while remaining stdlib-only.
- **Vector memory** — `VectorMemory` cosine-ranks vectors through injectable
  `EmbeddingClient`; `LiteLLMEmbeddingClient` is lazy and available through
  the optional `memory` extra. Embedding backend faults preserve stored text
  and make recall empty rather than interrupting an Agent run.
- **Async MCP client** — `AsyncMCPClient` mirrors the synchronous tools-only
  client through the SDK-standard `asyncio.to_thread` transport bridge, so
  handshake, correlation and exception semantics cannot drift.
- **Docker plugin isolation** — directory plugins can explicitly declare
  `isolation: docker`; `DockerPluginLoader` builds/runs them as MCP servers
  with read-only root, disabled network by default, CPU/memory caps, and
  best-effort cidfile cleanup. Host-side Agent permission/audit gates remain
  authoritative because returned tools are MCP adapters.

### Fixed

- **Sub-agent SpawnBudget guardrails** — opt-in root-agent charging via
  `DelegateTool(charge_root_tool_calls=True)` now shares the tree budget under
  the stable `root` id; sync and async guarded streaming paths charge completed
  tool calls and enforce each agent's repetition circuit breaker.
- **Docker run wrapper hardening** — read-only containers now receive a
  writable `/tmp` tmpfs by default (pass `tmpfs=[]` to opt out), and unsafe
  host mounts including Docker sockets, `/`, and sensitive system directories
  are rejected unless explicitly opted in with `allow_unsafe_mounts=True`.
- **Docker run sandbox hardening (breaking default change)** —
  `docker_run_wrapper` now creates containers with a read-only root
  filesystem, all Linux capabilities dropped, and `no-new-privileges` by
  default. Review workflows when upgrading: images that write directly to
  their container filesystem must disable `read_only` or use an explicitly
  mounted writable volume.
- **Workspace execution boundaries** — `LocalWorkspace` now refuses host
  shell execution rather than presenting a `cwd` restriction as a sandbox;
  use Docker, Kubernetes, or a remote platform workspace for command text.
  `KubernetesWorkspace` now rejects lexical path traversal for all direct
  file operations and command working directories.
- **Resource bounds** — `Agent` timeout-managed tools now hold one of a
  bounded set of execution slots until they actually finish, preventing hung
  synchronous tools from accumulating queued work. `AgentServer` now bounds
  retained run records and active HTTP handlers.
- **MCP subprocess diagnostics** — `StdioTransport` briefly waits for a
  child exit status after stdout EOF, avoiding a race that reported a dead
  subprocess as still running.

- **Docker plugin sandbox hardening** — Docker-isolated plugins now cap PIDs,
  drop all Linux capabilities, prohibit privilege escalation, run as an
  unprivileged image user, pin the in-container SDK to the host version, and
  bound Docker build operations with a timeout.
- **Async MCP concurrency** — `AsyncMCPClient` now serializes concurrent
  initialize, tool-list, tool-call and close operations so a shared sync
  transport cannot deliver one request's response to another caller.

- **Parallel sub-agent safety** — shared event, audit, observability and
  metrics sinks now synchronise concurrent writes. Multiple `delegate` tool
  calls in one parallel tool batch can safely run sub-agents at the same time
  without racing subscribers, losing metric updates, or corrupting JSONL
  audit records.

### Security & Runtime Hardening (post-#197)

Remediation of the security-boundary and runtime issues left open after the
Agent Core / Enterprise integration (no new milestone). Reader:
`docs/architecture/post_197_security_runtime_hardening.md`.

- **P0 A2A authorization (breaking, security-motivated)** — `A2AAdapter.submit`
  no longer accepts caller-provided `allowed` / `authorized` booleans. The only
  authorities are a configured `authorizer` or `EnterpriseSecurity` gate; with
  neither the adapter DENIES. Peer identity must be registered and match a
  supplied principal; tenant isolation and child-principal escalation are
  enforced; denied requests never reach the inbox; denials are audited
  (redacted). Peer registry is bounded (`max_peers`).
- **P0 MCP authorization (breaking, security-motivated)** — `MCPAdapter.invoke`
  no longer accepts `allowed`. Authorization is decided at invoke time before
  any side effect: `EnterpriseSecurity` gate or authorizer, else DENY. Tool
  identity is checked (unknown tool / not-configured / unregistered tool deny),
  transport vs execution vs tool failures are distinct
  (`transport_unavailable` / `execution_error` / `tool_error`), audit carries a
  correlation id.
- **P1 Tenant isolation fail-closed** — `TenantScoped` denies unknown resources
  by default, adds explicit public (`register_public`) vs tenant-scoped
  resources, and a caller can no longer self-declare a resource public.
  `AgentPlatform(profile="enterprise").create_agent` now FAILS CLOSED by default
  (`security_require_tenant/known_resource/known_principal=True`) and associates
  the agent's own tools with its principal tenant so they are usable while
  cross-tenant/unknown resources stay denied.
- **P1 Autonomy result consumption** — new `AutonomyDecision` contract
  (continue/replan/stop/request_clarification/no_action/unsupported); Agent Core
  consumes it (`agent.autonomy_decision`, `agent.autonomy_stop`,
  `agent.autonomy_replanned`, `agent.autonomy_replan_ignored`,
  `agent.autonomy_timed_out`). Replanning is bounded by `autonomy_replan_limit`;
  stop ends the run gracefully; unsupported decisions are reported explicitly,
  never simulated. `autonomy_timeout` bounds a slow autonomy engine (sync +
  async).
- **P1 Multi-Agent honest capability status** — the orchestrator tracks
  delegations as PENDING metadata only (never fabricated `COMPLETED`) and
  reports `capability="metadata_only"`, `execution="not_executed"`. No
  "fully integrated" claim is made.
- **P1 Bounded Metrics rejection tracking** — rejected metric names are a
  bounded ring (`max_rejected_names`) with a lossless `rejected_total` counter.
- **P1 Bounded, thread-safe Enterprise audit store + timestamp serialization** —
  `EnterpriseSecurity(max_audit_records=...)` evicts the oldest record (counted
  via `dropped_records`); `AuditRecord.to_dict()` now serializes `timestamp` and
  `timestamp_iso` while keeping every historical key.
- **P2 Bounded collections** — `DelegationCoordinator`, `InMemoryBus`, `EventSink`,
  `WorkerRegistry`, `TaskManagement`, `ExperienceOptimizer`, `KnowledgeGraph`
  edges, `SkillIntelligence` audit all have explicit bounds and overflow
  counters (never silently growing memory).
- **Tests** — new `tests/test_post197_security_runtime_hardening.py` (69): A2A /
  MCP deny-by-default matrices, tenant isolation, autonomy consumption,
  multi-agent honesty, metric/audit bounds, collection bounds, sync/async parity.
  Full suite: 2409 passed / 15 skipped / 13 deselected / 1 pre-existing
  `textual` TUI failure.

### Post-198 Tenant & Identity Security Hotfix

Narrow, focused security remediation (PR #199) closing two gaps still reachable
after the post-#197 hardening. Reader:
`docs/architecture/post_197_security_runtime_hardening.md` (§ Post-198).

- **P0 Tenant scope can no longer be bypassed by `require_tenant=False`.**
  `EnterpriseSecurity.authorize` previously ran the tenant-scope checks only
  `if require_tenant_scope and ctx.principal.tenant_id`, so a missing/empty
  tenant skipped them entirely on the A2A/MCP path. Now `require_tenant_scope
  =True` validates tenant identity independently: missing / empty /
  whitespace-only tenant → deny (`missing_tenant`); **unregistered tenant** →
  deny (`unknown_tenant`); unregistered resource → deny (`unknown_resource`);
  wrong tenant → deny (`cross_tenant`). `TenantScoped` grows a known-tenant
  registry: `register(resource, tenant)` marks its owner known, and
  `register_tenant(tenant_id)` registers a tenant explicitly (needed for
  tenants that only access public resources). A **public resource now requires
  a registered tenant** and never bypasses tenant/principal validation.
- **P0 A2A principal identity is mandatory.** `A2AAdapter.submit(peer, task,
  *, principal, ...)` requires a valid authenticated `principal`: missing /
  empty / whitespace-only id → deny (`identity_required`); normalized id not
  equal to the registered `peer` → deny (`identity_mismatch`). Identity is
  validated before any authorization or side effect; the removed
  `allowed`/`authorized` booleans are not reintroduced.
- **Authorization ordering / side-effect safety** — for A2A and MCP,
  authorization completes before the inbox, tool execution or transport; a
  denial never mutates protected state and never produces a fake success.
- **Sync/async parity** — the shared A2A/MCP adapters are exercised through
  both the sync `Agent` and `AsyncAgent` loops.
- **Migration / compatibility** — `A2AAdapter.submit` now requires the
  `principal` kwarg; tenant-scope enforcement now requires tenants to be
  registered (implicitly or via `register_tenant`). Both are security-
  motivated denials, documented in the migration section.
- **Tests** — new `tests/test_post198_tenant_identity_security.py` (43):
  EnterpriseSecurity tenant-scope matrix, A2A identity + tenant denials, MCP
  tenant denials, denial-before-side-effect invariants, no caller-boolean
  override, sync/async parity. Full suite: 2452 passed / 15 skipped / 13
  deselected / 1 pre-existing `textual` TUI failure.

## [0.2.0] — 2026-08-24

Stage 5 — Production readiness: closes the main feature gaps against the
mature agent SDKs (OpenHands, OpenAI Agents, LangChain/LangGraph, Pydantic
AI, AutoGen, Google ADK, Claude Agent SDK).

### Added

- **Structured output** — `Agent.run(..., output_schema=schema)` (sync +
  async): the final answer is parsed as JSON and validated against the
  schema (`tool/validation.py` subset); failed answers become correction
  turns (`structured_retries`, default 2). Parsed value on
  `agent.structured_output`; events `agent.structured_output_parsed` /
  `_retry` / `_invalid`. New helper module `agent/structured.py` and the
  public `validate_value()` in `tool/validation.py`.
- **Usage / cost tracking** — `llm/usage.py` (`UsageAccumulator`,
  `UsageSnapshot`); `agent.usage` totals across runs, one `llm.usage`
  event per LLM turn, `RunTrace.usage()` aggregated into
  `to_summary()["usage"]`. `LiteLLMClient` fills `usage["cost_usd"]`
  best-effort via `litellm.completion_cost` (sync + async clients).
- **OpenTelemetry export** — `observability/otel.py`
  (`OTelObservabilityLogger`): runs become `kinetic.run` spans, events
  become span events; optional extra `pip install kinetic-agent-sdk[otel]`.
- **Metrics** — `observability/metrics.py` (`MetricsCollector`): event
  counts, tool calls/failures, token totals, run durations via
  `snapshot()`.
- **Ask-user tool** — `ask_user/` (`AskUserTool`): the agent asks the
  operator a question mid-run through an injectable handler (CLI
  `input()` fallback).
- **Long-term memory** — `memory/` package: `MemoryProvider` ABC,
  `InMemoryMemory` + `JsonFileMemory` (keyword-overlap ranking),
  `MemoryTool` (store/search/list/clear). `Agent(memory=...)` auto-recalls
  before a run (`agent.memory_recalled`) and stores the Q/A after it
  (`agent.memory_stored`).
- **Agent server** — `server/` (`AgentServer`): stdlib-only REST API
  (`GET /health`, `POST /runs`, `GET /runs/<id>`) with optional bearer
  token auth and a 1 MB body cap.
- **Checkpointing** — `conversation/checkpoint.py`: `fork_store` (branch a
  saved conversation) and `rewind_state` (truncate to a replay-valid
  boundary; dangling `tool_use` cuts raise `CheckpointError`).
- **Eval harness** — `eval/` package: `EvalCase`, callable scorers
  (`exact_match`, `contains_expected`, `no_tool_failures`,
  `tool_called(name)`), and `EvalRunner` producing aggregate reports with
  per-case `RunTrace`.
- **Docker sandbox adapters** — `terminal/docker.py`
  (`docker_exec_wrapper`, `docker_run_wrapper`) + `TerminalTool(
  command_wrapper=...)`: commands execute as `<wrapper> bash -c <cmd>`
  inside a container; the tool's timeout/process-group kill still applies.
- **Async sub-agents** — `subagent/async_delegation.py` +
  `subagent/async_tool.py`: `spawn_async_subagent` / `run_async_subagent`
  / `AsyncDelegateTool` mirroring the sync path, including the guarded
  LLM client (budget + circuit breaker) and shared-tree budget.
- **MCP reconnect** — `MCPServerRegistry.reconnect(name)`: close the
  cached client and re-handshake (heals dead pipes on server restart).
- **Examples** — `examples/01_quickstart.py`,
  `02_server_and_structured_output.py`, `03_eval_and_memory.py` (all
  offline-runnable).

### Changed

- `LLMResponse.usage` values are now `Any`-typed (token counts stay ints;
  `cost_usd` is a float).
- `RunTrace.to_summary()` includes a `usage` entry.
- `Agent` / `AsyncAgent` gained `memory`, `memory_recall_limit` and
  `output_schema` / `structured_retries` (on `run()`).

## [0.1.0] — 2026-08-21

Stages 1-4 + hardening + async loop: core tool-calling loop, FLASH/MAX
routing, context compaction, secret management, security/observability/
hooks/testing, git/workspace/profiles/MCP/skills/plugin/subagent,
persistence, cancellation, streaming, full async layer.
