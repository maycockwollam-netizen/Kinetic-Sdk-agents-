# ADR-0007 — Phase 1 Advanced Agent Intelligence & Autonomy

- Status: Accepted (PR #194-#201 consolidated)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/autonomy/` + opt-in Agent wiring

## Context
After #189-#193 (task/reliability/intelligence/planning/execution_excellence),
the Agent could plan, execute, recover, reason and coordinate tools. Phase 1
adds eight autonomous-intelligence capabilities over the existing core, all
advisory and reusable.

## Decision
Add `agent/autonomy/` with eight engines + one orchestrator over a shared
`PhaseContext`:
- #194 memory_intelligence.py (reuses `kinetic_sdk.memory` provider),
- #195 learning.py (experience → evidence-based recommendations, advisory),
- #196 self_evaluation.py (evidence-gated PASSED..NOT_EVALUATED + regression),
- #197 knowledge_graph.py (typed graph + provenance + bounds),
- #198 task_management.py (prioritise/progress/cancel/stale/blocked/budget),
- #199 predictive_decision.py (weighted ranking + deterministic fallback),
- #200 skill_intelligence.py (registry/selection/audit; never auto-trusts),
- #201 experience.py (progress/explanation + redundant-call flagging),
- orchestrator.py — `AutonomyOrchestrator` with selective activation and
  graceful degradation (None engine => skipped; no circular imports).

Safety: engines are advisory; they never execute tools, grant permissions,
bypass approval/governance, store secrets, or self-modify code. Agent/AsyncAgent
opt-in `autonomy` param (unchanged behaviour when unset).

## Consequences
25 new tests (unit per engine + orchestrator + security no-bypass + Agent opt-in
parity). Full suite 2306 passed / 11 skipped / 13 deselected; ruff clean; mypy
only the pre-existing env-blocked cli line; architecture baseline regenerated
(0 new cycles). Live-runtime performance metrics are NOT MEASURED.