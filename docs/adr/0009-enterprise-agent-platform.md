# ADR-0009 — Enterprise Agent Platform (Phase 3)

- Status: Accepted (PR #207-#210 consolidated)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/{enterprise_security,operations,integrations,platform}/`

## Context
After #189-#195 the Agent could execute, reason, plan, coordinate tools,
collaborate multi-agent and self-evaluate. Phase 3 (final roadmap phase)
adds a coherent platform: enterprise security, observability/operations,
protocol integration (MCP + A2A) and a unified composition platform.

## Decision
Add four modules (all advisory over the existing core, no duplicate systems):
- `agent/enterprise_security/` (#207) — Principal/SecurityContext,
  DenyByDefaultPolicy + allowlist processors, tenant-scope guardrail, audit
  records; a policy-evaluation failure DENIES (never silently grants).
- `agent/operations/` (#208) — bounded Metrics, health contract, diagnostics,
  safe operational controls (drain/shutdown require auth), in-memory alerting.
- `agent/integrations/` (#209) — protocol-neutral IntegrationRegistry + MCP
  adapter (permission-checked over existing MCP) + A2A local adapter
  (documented subset, untrusted external agents validated, never override
  system policy).
- `agent/platform/` (#210) — AgentPlatform (typed config + DI + deterministic
  lifecycle initialize→start→health→drain→shutdown/close, profiles, ready()).
Direct Agent/AsyncAgent use stays unchanged.

## Consequences
21 new tests; full suite 2353 passed / 11 skipped / 13 deselected; ruff clean;
mypy only pre-existing env-blocked cli lines; baseline regenerated (0 new
cycles; 51 packages). Live performance NOT BENCHMARKED; cross-host distributed
deployment DEFERRED (documented).