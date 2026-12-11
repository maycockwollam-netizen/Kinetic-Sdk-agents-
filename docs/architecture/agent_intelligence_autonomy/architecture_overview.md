# Overview
- agent/autonomy/context.py — PhaseContext/budget shared by all engines.
- Eight engine modules (one per PR milestone). Each is pure/deterministic/
  offline by default (no API key to run tests).
- orchestrator.py — AutonomyOrchestrator composes them over one PhaseContext
  with selective activation and graceful degradation (None engine => skipped).
- Agent/AsyncAgent opt-in `autonomy` param; no behaviour change when unset.
