# 03 — Engine contracts (M0 design for PR #191)

Each engine exposes a thin Protocol + pure implementation. All records are
JSON-safe (no live objects) and validated.

## M1 Goal (`goal.py`)
- `Goal(task, main_goal=str, sub_goals, assumptions, constraints)`
- `GoalConstraint(id, kind="must|must_not|should|should_not", statement)`
- `GoalCriterion(id, statement, verifiable: bool)`
- `GoalDependency`, `GoalPriority`, `GoalStatus`
- `GoalUnderstandingResult(goal, missing, ambiguous, contradictions,
  completeness_problems: list[GoalProblem])`
- `GoalUnderstander.analyze(task, tools) -> GoalUnderstandingResult` —
  deterministic heuristics + optional `LLMStructuredGoalAnalyzer` (coerced via
  `StructuredDecision`/LLM), with fail-open semantics.
- `GoalValidator.may_proceed(result) -> (bool, reasons)` — never promotes
  unconfirmed assumptions to facts.

## M2 Reasoning (`reasoning.py`)
- `ReasoningStrategy` enum (DIRECT, DECOMPOSE, VERIFY_FIRST, MERGE, REQUIRE_INFO)
- `ReasoningStep(id, goal, deps, status, strategy, output_hint)`
- `ReasoningTrace(steps, outcomes)`
- `ReasoningPolicy(max_steps, deadline, max_cost)`
- `ReasoningOrchestrator.check(step) -> DIRECT|LLM|STOP_WHEN_ENOUGH` (pure)

## M3 Decision (`decision.py`)
- `DecisionOption(id, label, requires_approval, risks)`
- `DecisionCriterion`, `DecisionEvidence`, `DecisionRisk`, `DecisionConfidence`
- `DecisionResult(chosen, alternatives, criteria_scores, risks, confidence,
  requires_approval, explanation)`
- `DecisionEngine.evaluate(options, criteria, evidence) -> ranked DecisionResult`
  (weighted scoring, deterministic); `DecisionPolicy.approval_class`.

## M4 Strategy (`strategy.py`)
- `ExecutionStrategy(id, name, decomposition_level, default_tool, model_hint)`
- `StrategyCandidate(strategy, score, reasons)`
- `StrategySelection(chosen)` + `StrategyTransition(from,to,reason)` +
  `StrategyHistory`
- `StrategySelector.select(context) -> StrategySelection` +
  `select_candidate(candidates)` scoring; `StrategySafety.max_transitions`,
  anti-oscillation, anti-repeat.

## M5 Uncertainty (`uncertainty.py`)
- `UncertaintyCategory`, `UncertaintySignal`, `UncertaintyAssessment(ua_signals,
  resolved)`
- `ConfidenceAssessment(source, score, calibrated=False)` — keeps source
  (model-reported vs evidence vs execution vs policy) distinct; never treats an
  LLM self-report as a calibrated probability.
- `Contradiction(id, between, statement)`; `UncertaintyResolver.strategy(...)`.

## M6 Reflection (`reflection.py`)
- `ReflectionContext(task, evidence, failure_reason)` /
  `ReflectionFinding`, `ReflectionResult`
- `CorrectionProposal(kind, target, rationale)` / `CorrectionDecision(accepted)`
- `ReflectionPolicy(budget, max_corrections, deadline)`; triggers: failed step,
  unexpected tool result, verification failure, timeout, contradiction,
  stuck, strategy ineffectiveness, completion review.
- `ReflectionEngine.reflect(...) -> list[CorrectionProposal]`; `apply` only
  through the agent's existing controls.

## M7 (`orchestration.py`)
- `IntelligenceContext` (shared), `IntelligenceResult(run_id, goal_result,
  reasoning_trace, decisions, strategy_selection, uncertainty, reflections,
  corrections, status, latency_us)`.
- `IntelligenceOrchestrator.run(ctx, dispatcher) -> IntelligenceResult` where
  `dispatcher` is an injected `IntelligenceBackend` (LLM/tool calls abstracted)
  so tests use scripted backends (no network), then wire a real backend via
  existing `LLMClient`/tools.
- `IntelligenceOrchestrator` emits events `intelligence.{started,goal_understood,
  reasoning_iteration, decision.created, strategy.selected, strategy.changed,
  uncertainty.detected, reflection.triggered, correction.proposed,
  correction.accepted, correction.rejected, budget_exhausted, failed, completed}`
  with correlation ids.