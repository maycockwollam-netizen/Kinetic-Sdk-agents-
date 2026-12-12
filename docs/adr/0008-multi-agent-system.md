# ADR-0008 — Multi-Agent System (Phase 2)

- Status: Accepted (PR #202-#206 consolidated)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/multi_agent/` + opt-in Agent wiring

## Context
After #189-#194 the Agent could execute/reason/plan/coordinate tools and
collaborate via sub-agent delegation. Phase 2 adds a cohesive multi-agent
subsystem: collaboration, safe delegation, typed communication, a conservative
distributed-runtime foundation, and multi-agent evaluation — all advisory.

## Decision
Add `agent/multi_agent/` with five engines + one orchestrator:
- collaboration.py (#202) — identity, shared (controlled) context, patterns,
  conflict classification, collaboration results.
- delegation.py (#203) — policies (depth/concurrency/budget/type/capability),
  cycle detection, aggregation; child never exceeds parent policy.
- communication.py (#204) — typed envelopes + InMemory/Sqlite buses with
  explicit delivery semantics (no exactly-once), validation, observability.
- distributed.py (#205) — worker lifecycle/registry + monotonic lease fencing;
  scope HONESTLY in-process/single-host (cross-host not faked).
- evaluation.py (#206) — deterministic metrics + direction-aware single-vs-multi.
- orchestrator.py (M6) — `MultiAgentOrchestrator` with selective activation +
  graceful degradation; Agent/AsyncAgent opt-in `multi_agent`.

Safety: no permission/approval/governance bypass; messages are data; unbounded
delegation/queues bounded; stale lease holders fenced; no exactly-once claim.

## Consequences
26 new tests; full suite 2332 passed / 11 skipped / 13 deselected; ruff clean;
mypy only the pre-existing env-blocked cli line; baseline regenerated (0 new
cycles; 47 packages). Cross-host distribution is DEFERRED (documented).