# Architecture

- agent/execution_excellence/context.py — shared ExecutionContext(budget,
  deadline, cancellation) + run_id/task_id/session_id correlation.
- adaptive.py — ExecutionStrategy, FailureClass, RuntimeFeedback,
  AdaptiveEngine.decide -> AdaptationDecision (CONTINUE/REPLAN/RETRY/
  CHANGE_STRATEGY/WAIT/REQUEST_APPROVAL/BLOCK/COMPLETE). Retry only when safe
  (reuses #190 RecoveryCategory/should_retry). Never a blind retry; never
  blocks on cancellation/budget; adaptation budget bounded.
- verification.py — EvCriterion/EvidenceCollection/VerificationReport with
  states NOT_REQUIRED..BLOCKED; deterministic validators (schema/artifact/
  evidence); FALSE-COMPLETION prevention (tool success != task success).
- tool_orchestration.py — CandidateTool + ToolOrchestrator (capability
  matching/ranking/explanation), ToolSequencer, detect_conflicts. Advisory:
  never executes, never bypasses ToolExecutionRegistry/permission.
- context_intelligence.py — ContextIntelligence (relevance, priority-tier
  budgeting, compression with must-preserve, bounded retrieval, preservation
  invariants). Never drops security/requirements/ids/evidence.
- orchestrator.py — ExecExcellenceOrchestrator composing the four over one
  ExecutionContext + safety invariants (no BLOCKED plan executes, etc.).
- Agent/AsyncAgent opt-in: execution_excellence param + offer_execution_feedback().
