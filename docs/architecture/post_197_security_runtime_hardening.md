# KINETIC Post-197 — Security Boundary & Runtime Hardening

This document describes the remediation pass that closes the remaining security
boundary and runtime issues left open after PR #197 ("KINETIC Agent Core —
Unified Execution & Enterprise Integration Hardening"). It introduces **no new
milestone** and **no new orchestration framework**.

The governing principle is the same as PR #197:

> A caller-provided boolean is NOT an authorization decision. A missing
> authorizer / identity / tenant is DENY. An in-memory collection is bounded.
> A capability that is not actually executed is not reported as done.

## 1 — A2A authorization contract (P0)

### Root cause

`A2AAdapter.submit(peer, task, *, allowed=True, authorized=None)` let a *caller*
confirm its own request (`authorized=True`), bypassing the configured
authorizer — and `_peer_authorized` returned `True` when no authorizer was set.

### Fix

* `allowed` / `authorized` booleans are **removed** from `submit()`. There is no
  caller-controlled authorization path anymore.
* Authorization is decided **at the inbox boundary** by exactly one authority:
  * a configured `authorizer(peer, task) -> bool`, OR
  * a configured `EnterpriseSecurity` gate (`A2AAdapter(security=...)`, which
    also enforces tenant isolation and policy), OR
  * **DENY** when neither is configured (no trust decision → deny).
* Peer identity is verified: the peer must be registered, and a supplied
  `principal` may not claim a different identity than the peer
  (`identity_mismatch` denial).
* A child principal (via `derive_child_principal`) can never exceed the parent's
  capability set — the security gate denies escalation. A parent's
  non-delegated capabilities never transfer.
* Every denial is recorded (audit callback, redacted) and the request is **never
  placed in the inbox** until authorization succeeds.
* The peer registry is bounded (`max_peers`); registration past capacity is
  rejected with `False` and counted.

Migration (breaking, security-motivated): callers that passed `allowed=True` /
`authorized=True` must instead configure an `authorizer` or `security` gate.
There is **no compatibility shim**: keeping a bypass for compatibility is
explicitly out of scope.

| Scenario | Expected | Verified |
|---|---|---|
| authorizer allow | accepted | `test_a2a_authorizer_allow_accepts_into_inbox` |
| authorizer deny | denied, not inboxed | `test_a2a_authorizer_deny_rejects_and_never_inboxes` |
| no authorizer | DENY | `test_a2a_missing_authorizer_default_deny` |
| caller `authorized=True` + authorizer deny | DENY (bypass gone) | `test_a2a_caller_cannot_self_confirm_with_authorized_flag` |
| missing identity + security gate | DENY | `test_a2a_missing_identity_denied_with_security_gate` |
| identity mismatch | rejected | `test_a2a_identity_mismatch_rejected` |
| tenant mismatch | DENY | `test_a2a_tenant_mismatch_denied` |
| child escalation | DENY | `test_a2a_child_privilege_escalation_denied` |
| authorizer exception | fail closed | `test_a2a_authorization_exception_fails_closed` |
| denial audited (redacted) | audit entry, no secret | `test_a2a_denial_is_audited_redacted` |

## 2 — MCP authorization contract (P0)

### Root cause

`MCPAdapter.invoke(..., allowed=True)` defaulted to allow and the authorizer was
optional — so an adapter invoked directly (without a caller-remembered check)
could execute a real MCP tool with no independent authorization.

### Fix

* `allowed` is **removed**. The adapter authorizes **at invoke time** before any
  side effect, and denies by default:
  * `EnterpriseSecurity` gate (`security` + `security_context` / `principal`),
  * or an explicit `authorizer(tool, arguments)`,
  * or **DENY** (`unauthorized`) when neither exists.
* Tool identity is verified:
  * `not_configured` — no real tool set attached;
  * `unknown_tool` — tool not in the attached set;
  * a real tool that is *not* in the operator's `allowed_tools` registry is
    DENIED (`unauthorized`, "unregistered tool").
* Outcome classification is honest and distinct — never a fake success:
  `not_configured` / `unknown_tool` / `unauthorized` /
  `transport_unavailable` (dead/timeout transport) / `execution_error` /
  `tool_error` / `ok: True`.
* Tenant + principal context propagate through `security.authorize`
  (`require_tenant_scope=True`); cross-tenant and missing-context calls are
  denied.
* Audit records carry the caller-supplied `correlation_id`.

| Scenario | Expected | Verified |
|---|---|---|
| no authorizer, real tool | DENY, no side effect | `test_mcp_no_authorizer_default_deny`, `test_mcp_authorizer_deny_no_side_effect` |
| authorizer allow | executed | `test_mcp_authorizer_allow_dispatches` |
| EnterpriseSecurity deny / allow | DENY / allow | `test_mcp_enterprise_security_deny`, `..._allow` |
| missing SecurityContext | DENY | `test_mcp_missing_security_context_denied` |
| unknown tool | `unknown_tool` | `test_mcp_unknown_tool_denied` |
| unregistered tool | DENY | `test_mcp_unregistered_tool_denied` |
| tenant mismatch | DENY | `test_mcp_tenant_mismatch_denied` |
| transport unavailable | `transport_unavailable` | `test_mcp_transport_unavailable` |
| invocation exception | `execution_error` | `test_mcp_invocation_exception_is_execution_error` |
| direct adapter cannot bypass security | DENY | `test_mcp_direct_adapter_invocation_cannot_bypass_enterprise_security` |
| audit correlation id | preserved | `test_mcp_correlation_id_in_audit` |

## 3 — Tenant isolation & unknown-resource fail-closed (P1)

### Root cause

`TenantScoped.can_access` returned `True` for an *unregistered* resource, so an
unknown resource could pass the tenant-ownership check.

### Fix

* `TenantScoped` distinguishes three explicit states: unknown (never
  registered) → **DENY by default** (`fail_closed=True`); public
  (`register_public`) → accessible to any **registered** tenant principal
  (see the Post-198 hotfix below — it never bypasses tenant validation);
  tenant-scoped (`register`) → accessible only to its owning tenant.
* `can_access` never passes an empty tenant id, and a caller **cannot**
  self-declare a resource public at call time — only owner-level
  `register_public` does.
* `EnterpriseSecurity.authorize` treats a tenant-scope-required unknown resource
  as `validation:unknown_resource` (a distinct, audited deny reason).
* `fail_closed=False` is the documented *legacy* escape hatch for non-enterprise
  callers only; the Enterprise profile never uses it.
* `AgentPlatform.create_agent` makes the **ENTERPRISE profile fail closed by
  default**: `security_require_tenant`, `security_require_known_resource` and
  `security_require_known_principal` default to `True` (explicit caller kwargs
  win), and the agent's own tools are registered as known resources + associated
  with the agent's principal tenant so they are usable out of the box while
  cross-tenant / unknown resources stay denied.

| Scenario | Expected | Verified |
|---|---|---|
| known resource, same tenant | ALLOW | `test_tenant_known_same_tenant_allowed` |
| known resource, different tenant | DENY | `test_tenant_known_different_tenant_denied` |
| unknown resource | DENY (fail-closed) | `test_tenant_unknown_resource_fail_closed` |
| missing tenant | DENY | `test_tenant_missing_tenant_denied` |
| public resource | ALLOW | `test_tenant_public_resource_accessible` |
| caller self-declared "public" | not possible | `test_tenant_caller_cannot_self_declare_public` |
| Enterprise profile | fail-closed + own tools usable | `test_platform_create_agent_propagates_security` |
| legacy profile | compatible | `test_legacy_tenant_scope_fail_open_still_denied_for_unknown` |
| sync/async parity | same decision | `test_tenant_isolation_sync_async_parity` |

## 4 — Autonomy result consumption (P1)

### Root cause

`Agent.autonomy` was invoked and its result stored/emitted, but the decision was
**never consumed** by the execution loop (`PhaseResult.decision` was always
`None`).

### Fix

* New `AutonomyDecision` enum (`continue`, `replan`, `stop`,
  `request_clarification`, `no_action`, `unsupported`) and
  `PhaseResult.decision` / `decision_reason`.
* `consume_autonomy_decision(result)` (shared, sync+async) maps a proposal to an
  `AutonomyActionTaken` — a **bounded**, validated Agent Core action.
* Agent Core **consumes** it each round (and once at run start):
  * `continue` / `no_action` / `none` → no disturbance;
  * `replan` → `_maybe_replan()` re-runs the planner, bounded by
    `autonomy_replan_limit` (default 3) — a replan loop can never spin forever;
  * `stop` → the run ends gracefully (no fabricated answer);
  * `request_clarification` / invalid / unknown → reported **explicitly** as
    `unsupported` (never simulated, never silently ignored).
* `autonomy_timeout` bounds a slow autonomy engine (sync: tool executor;
  async: `asyncio.wait_for`); a timeout is fail-soft
  (`agent.autonomy_timed_out` event, no proposal).
* **Security invariants are unchanged**: autonomy is a *proposal* layer. It
  never executes tools, never grants permissions, never mutates the security
  context, never exceeds the run budget/deadline (`max_iterations` /
  `RunBudget` still cap the run) and never marks a task complete by itself.

| Scenario | Expected | Verified |
|---|---|---|
| continue | run unaffected | `test_autonomy_continue_decision_does_not_disturb_run` |
| replan | planner re-invoked, bounded | `test_autonomy_replan_is_consumed_bounded` |
| stop (start / round) | run ends, no answer fabricated | `test_autonomy_stop_at_start_ends_run_without_fabrication`, `..._after_round...` |
| invalid decision | explicit unsupported, run continues | `test_autonomy_invalid_decision_is_unsupported_not_silent` |
| request clarification | explicit unsupported | `test_autonomy_request_clarification_is_unsupported_explicitly` |
| autonomy exception | fail-soft | `test_autonomy_exception_is_fail_soft` |
| autonomy timeout | fail-soft | `test_autonomy_timeout_is_fail_soft` |
| async parity | same stop contract | `test_autonomy_stop_via_async_parity` |

## 5 — Multi-Agent actual capability status (P1)

**Status: metadata-only (honest).** The enterprise `MultiAgentOrchestrator`
coordinates collaboration metadata; it does **not** spawn or execute child
agents. PR #197's own limitations already stated this; this pass removes the
one *deceptive* detail — delegations were recorded as `COMPLETED` even though
nothing ran.

### Fix

* `MultiAgentOrchestrator.run` tracks delegations as **PENDING proposals** and
  reports `capability="metadata_only"`, `execution="not_executed"`. No
  `COMPLETED` state is fabricated.
* The docs and events stay truthful: **real delegation is NOT reported as PASS**.
  Real, isolated, bounded child execution remains the Agent Core subagent
  machinery (`subagent.run_subagent`, `DelegateTool`); wiring the enterprise
  orchestrator to that machinery is future work and is **not** claimed here.
* `DelegationCoordinator` (used for depth/concurrency/budget policy) is bounded
  (`max_tracked`, dropped counter) and still enforces depth/concurrency/budget.

| Scenario | Expected | Verified |
|---|---|---|
| delegation not fabricated | PENDING metadata only | `test_multi_agent_delegation_not_fabricated` |
| depth exceeded | rejected | `test_delegation_depth_exceeded` |
| capability status | honest `metadata_only` | `test_multi_agent_unsupported_capability_behavior` |

## 6 — Bounded Metrics rejection tracking (P1)

### Root cause

`Metrics._rejected` was an **unbounded set**: thousands of unique rejected names
could grow memory forever.

### Fix

* Rejected-name tracking is a bounded ring (`max_rejected_names`, default 1024)
  plus a monotonic **`rejected_total`** counter that is *lossless* (every
  rejection counted even when the ring overflows). No unbounded secondary
  collection is used. Thread-safe (existing lock).

| Scenario | Expected | Verified |
|---|---|---|
| normal / existing metric | counted | `test_metrics_normal_and_existing_at_capacity` |
| new metric at capacity | rejected | `test_metrics_new_metric_at_capacity_rejected` |
| 2000 unique rejected names | ring bounded, total 2000 | `test_metrics_thousands_of_rejected_names_stay_bounded` |
| overflow keeps observability | total exact, names bounded | `test_metrics_overflow_keeps_observability` |
| thread safety / snapshot | consistent | `test_metrics_thread_safety`, `..._snapshot_consistency...` |

## 7 — Bounded Enterprise audit store + timestamp serialization (P1)

### Root cause

`EnterpriseSecurity._audit` was a **list** appended indefinitely; `_record()` had
a `_dropped_audit` counter that was never used; `AuditRecord.to_dict()` omitted
`timestamp`.

### Fix

* `EnterpriseSecurity(max_audit_records=1000)` uses a **bounded, thread-safe**
  store: when full the OLDEST record is evicted and counted — `dropped_records`
  (never silent).
* `AuditRecord.to_dict()` now serializes `timestamp` (epoch float, lossless for
  round-trip) and `timestamp_iso` (ISO-8601 UTC) while keeping every historical
  key (`event_id`…`policy_version`) unchanged → schema is backward compatible.
* Records already carry `correlation_id`, `actor`, `action`, `resource`,
  `decision` and a **secret-redacted** reason (`redact_secrets`). No credentials
  are stored.
* The interface stays in-memory; a durable backend would come later through the
  same abstraction — the in-memory bounded store is not presented as durable.

| Scenario | Expected | Verified |
|---|---|---|
| timestamp in `to_dict` / round-trip | preserved | `test_audit_to_dict_includes_timestamp`, `..._round_trip...` |
| capacity / retention | oldest evicted | `test_audit_store_capacity_retention_and_dropped_count` |
| concurrent writes | atomic, bounded | `test_audit_concurrent_writes_thread_safe` |
| dropped counter | 4 of 7 evicted | (same test) |
| redaction + correlation | preserved / scrubbed | `test_audit_secret_redaction_and_correlation_id` |
| serialization keys | backward compatible | `test_audit_serialization_backward_compatible_keys` |

## 8 — Other collections reviewed (P2)

| Collection | Owner | Bound | Overflow behavior |
|---|---|---|---|
| `Metrics._rejected` | operations | ring + total counter | evict oldest, count |
| `EnterpriseSecurity._audit` | security | `max_audit_records` | evict oldest, count |
| `Alerting._alerts` | operations | `max_alerts` (existing) | evict oldest, count |
| `A2AAdapter._inbox` | integrations | `max_inbox` (existing) | reject `inbox_full` |
| `A2AAdapter._peers` | integrations | `max_peers` | reject registration |
| `DelegationCoordinator` | multi-agent | `max_tracked` | evict oldest terminal first, count |
| `InMemoryBus` mailboxes / dedup | multi-agent | `max_mailbox` / `max_seen` | reject full mailbox; ring dedup window |
| `EventSink` | multi-agent | `max_events` | evict oldest, count |
| `WorkerRegistry` | multi-agent | `max_workers` | reject at capacity |
| `TaskManagement._tasks` | autonomy | `max_tasks` | evict lowest-priority done then active, count |
| `ExperienceOptimizer` | autonomy | `max_notes` / `max_seen_calls` | evict oldest, count |
| `KnowledgeGraph` | autonomy | `max_nodes` / `max_edges` | raise at node limit; evict oldest edge, count |
| `SkillIntelligence._audit` | autonomy | `max_audit` | evict oldest, count |
| `LearningEngine._records` | autonomy | `max_records` (existing) | evict oldest |
| execution-feedback store | engine_integration | `execution_feedback_limit` (existing) | ring |

Every bound is tested in `tests/test_post197_security_runtime_hardening.py`.

## 9 — Backward compatibility

* All new constructor parameters are optional keyword-only with defaults that
  preserve historical behaviour (`max_peers`, `authorizer`, `security`, `audit`,
  `allowed_tools`, `autonomy_replan_limit`, `autonomy_timeout`,
  `max_audit_records`, `max_rejected_names`, `max_tracked`, ...).
* `A2AAdapter.submit` and `MCPAdapter.invoke` **removed the caller-controlled
  boolean parameters** (`allowed` / `authorized`). This is a **security-motivated
  breaking change** (an actual bypass); there is no compatibility shim, and the
  migration guide (this document §1–§2) tells callers to configure an
  `authorizer` / `EnterpriseSecurity` gate instead.
* `AuditRecord.to_dict()` is additive (new `timestamp` / `timestamp_iso`); all
  historical keys are unchanged.
* Non-enterprise `Agent`/`AsyncAgent` usage is byte-for-byte unchanged: every
  engine stage (autonomy, multi-agent) is opt-in; without them the loop behaves
  exactly as before.

## 10 — Public API migration guide

* **MCP adapters**: if you called `invoke(tool, args, allowed=True)`, pass an
  `authorizer` (or a `security` + `security_context`) in the constructor, and
  call `invoke(tool, args, principal=..., correlation_id=...)`.
* **A2A adapters**: if you called `submit(peer, task, authorized=True)`, either
  pass `authorizer` in the constructor or `security=EnterpriseSecurity(...)`;
  without an authority the adapter denies.
* **Enterprise platform**: `AgentPlatform(profile="enterprise")` now builds
  fail-closed agents (`security_require_*` default `True`). If you relied on
  those flags being off, pass them explicitly; they are validated defaults, not
  a regression.

## 11 — Verification results

* Full suite: **2409 passed / 15 skipped / 13 deselected / 1 failed** — the
  single failure is the pre-existing `test_execution_trace.py::test_slash_trace_after_run`
  (optional `textual` TUI dep, unrelated).
* New regression tests: `tests/test_post197_security_runtime_hardening.py` (69).
* Ruff (`F,E9,I`): clean (`ruff check kinetic_sdk tests`).
* Mypy: only the **pre-existing** `cli/` textual-TUI lines remain
  (`cli/main.py:437`, `cli/tui/widgets/composer.py:93`); all changed modules pass.
* `compileall` + import smoke: pass.
* Architecture: `sccs = 0` (no new cycles); `architecture_baseline.json`
  regenerated with **one additive** import
  (`agent.integrations.integrations -> kinetic_sdk.mcp.transport`).

## Integration matrix (post-hardening, honest)

| Component | Status | Evidence |
|---|---|---|
| A2A authorization | Implemented, deny-by-default | §1 tests |
| MCP authorization | Implemented, deny-by-default | §2 tests |
| Tenant isolation | Implemented, fail-closed | §3 tests |
| Autonomy consumption | Implemented (continue/replan/stop/none/unsupported) | §4 tests |
| Multi-Agent real delegation | **Metadata-only, NOT executed** (honest) | §5 tests |
| Metrics rejection bounds | Implemented | §6 tests |
| Audit bounds + serialization | Implemented | §7 tests |
| Other collections | Bounded | §8 tests |
| Enterprise profile | Fail-closed by default | §3 tests |

No blanket "fully integrated", "production ready" or "enterprise ready" claim is
made anywhere the code/tests do not prove it.

## Post-198 Tenant & Identity Security Hotfix

A narrow, focused follow-up (PR #199) closing two verified security gaps that
were still reachable after PR #198. Reader scope: `EnterpriseSecurity` /
`TenantScoped` / `A2AAdapter` / `MCPAdapter` / sync+async agent integration.
Focused suite: `tests/test_post198_tenant_identity_security.py` (43 tests).

### 1. Root causes

1. **Tenant scope bypass via `require_tenant=False`.** In
   `EnterpriseSecurity.authorize`, the tenant-scope block only ran
   `if require_tenant_scope and ctx.principal.tenant_id` — so a missing or
   empty tenant *skipped* the checks entirely when only `require_tenant_scope`
   was set (exactly the A2A/MCP call path, which passed
   `require_tenant_scope=True, require_tenant=False`). A public resource also
   granted access to *any* (even unregistered) tenant id.
2. **A2A principal identity was optional.** `A2AAdapter.submit` only compared
   identities when a `principal` happened to be present with a *truthy* id —
   a missing / empty / whitespace-only identity was effectively anonymous.

### 2. Corrected tenant-scope semantics

`require_tenant_scope=True` now validates tenant identity **independently of
`require_tenant`**:

1. A missing, empty, or whitespace-only tenant id is denied
   (`validation:missing_tenant`).
2. An **unregistered tenant** is denied (`validation:unknown_tenant`) — a
   tenant is only *known* after `TenantScoped.register_tenant(tenant_id)` or
   implicitly as the owner of a tenant-scoped resource (`register(...)`,
   which marks its owner known). An attacker can no longer mint an arbitrary
   tenant id.
3. An unregistered (non-public) resource is denied (`validation:unknown_resource`).
4. A resource owned by another tenant is denied (`validation:cross_tenant`).
5. A **public resource still requires a registered tenant** — it never bypasses
   tenant-identity or principal validation.

`require_tenant_scope=False` (or the agent loop default, which only enables
tenant scope when `security_require_tenant=True`) preserves the legacy
single-tenant / non-tenant-scoped behaviour unchanged.

### 3. Mandatory A2A principal identity validation

`A2AAdapter.submit(peer, task, *, principal, correlation_id="")` now requires a
**valid authenticated principal**. Before any authorization or side effect:

1. Missing principal / missing id / empty id / whitespace-only id → denied
   (`identity_required`).
2. The normalized (trimmed) id must equal the registered `peer` → else denied
   (`identity_mismatch`). A caller can never impersonate another peer.
3. Tenant validation (via the security gate) must also succeed.
4. Only then may the submission enter the inbox.

The removed caller-controlled booleans (`allowed` / `authorized`) from PR #198
remain removed and are **not** reintroduced.

### 4. Authorization ordering

For both A2A and MCP, authorization completes **before** any protected side
effect, in the order: request structure → authenticated principal → identity →
tenant → registered resource → policy → audit. A denial never reaches the
inbox (A2A), never executes the tool (MCP), and never invokes transport.

### 5. Sync/async coverage

The A2A and MCP adapters are shared by `agent.py` (sync) and `async_agent.py`
(async) — there is no separate async adapter API, so the same hardened path is
exercised by both execution modes. Parity is verified end-to-end through the
real `Agent` and `AsyncAgent` loops
(`test_sync_async_tenant_scope_parity_agent_loop`,
`test_sync_async_authorized_tool_executes_parity`).

### 6. Migration impact

* `A2AAdapter.submit` now requires the `principal` keyword argument — callers
  must provide a valid authenticated `Principal` whose id equals the target
  `peer`.
* Tenant-scope enforcement (`require_tenant_scope=True`, e.g. the A2A/MCP
  security gate and the enterprise agent profile) now requires tenants to be
  **registered**: either implicitly via `TenantScoped.register(resource,
  tenant)` or explicitly via `register_tenant(tenant_id)` (needed for tenants
  that only access public resources). Public resources no longer silently
  accept arbitrary tenant ids.
* These are security-motivated corrections; the failure mode is a hard,
  audited DENY (never an allow).

### 7. Tests and verification

Focused suite `tests/test_post198_tenant_identity_security.py` (43 tests):
missing/empty/whitespace/unknown tenant + principal; cross-tenant; unknown
resource; public-resource-with-unregistered-tenant; direct-adapter invocation;
denial-before-inbox / before-tool / before-transport; no caller-boolean
override; sync/async parity; all PR #198 hardening tests still pass.

Full suite after the change: **2452 passed / 15 skipped / 13 deselected /
1 failed** (the single failure is the pre-existing `textual` TUI test
`test_execution_trace.py::test_slash_trace_after_run`, unrelated). Ruff clean;
mypy reports only the pre-existing `cli/` errors; compileall + import smoke +
architecture (`sccs == 0`) all pass.
