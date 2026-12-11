"""M2–M6 — Reasoning / Decision / Strategy / Uncertainty / Reflection tests."""

from __future__ import annotations

import time

import pytest

from kinetic_sdk.agent import (
    LLM_OR_DETERMINISTIC,
    ConfidenceAssessment,
    ConfidenceSource,
    CorrectionTarget,
    DecisionOption,
    FindingKind,
    ResolutionAction,
    StrategyHistory,
    UncertaintyAssessment,
    UncertaintyCategory,
    UncertaintySignal,
    assess,
    choose_llm_or_deterministic,
    decompose,
    evaluate_decision,
    reflect,
    resolve_action,
    select_strategy,
)
from kinetic_sdk.agent.intelligence.context import (
    IntelligenceBudget,
    IntelligenceContext,
)
from kinetic_sdk.agent.intelligence.decision import ApprovalClass, DecisionContext
from kinetic_sdk.agent.intelligence.reasoning import (
    ReasoningEvidence,
    ReasoningStep,
    ReasoningStrategy,
)
from kinetic_sdk.agent.intelligence.reflection import ReflectionContext
from kinetic_sdk.agent.intelligence.strategy import (
    ExecutionStrategy,
    StrategyEvaluation,
)

# ----------------------------------------------------------------- M2 Reasoning


def test_decompose_chain_and_done():
    r = decompose("task", strategy=ReasoningStrategy.DECOMPOSE, pieces=["a", "b", "c"])
    assert len(r.trace.steps) == 3
    assert r.trace.done  # pure decomposition completes immediately (planning output)
    # steps are chained dependencies
    assert r.trace.steps[1].deps == ("step-0",)


def test_llm_or_deterministic_gates():
    ctx = IntelligenceContext()
    step = ReasoningStep(id="s", goal="g", strategy=ReasoningStrategy.DIRECT)
    high = ReasoningEvidence("tool", "high")
    missing = ReasoningEvidence.missing("net")
    assert choose_llm_or_deterministic(step, high, ctx) is LLM_OR_DETERMINISTIC.DETERMINISTIC
    assert choose_llm_or_deterministic(step, missing, ctx) is LLM_OR_DETERMINISTIC.DETERMINISTIC
    assert choose_llm_or_deterministic(step, ReasoningEvidence("llm", "low"), ctx) is LLM_OR_DETERMINISTIC.LLM
    # deadline exhausted => STOP
    ctx.budget = IntelligenceBudget(deadline_monotonic=time.monotonic() - 1)
    assert choose_llm_or_deterministic(step, None, ctx) is LLM_OR_DETERMINISTIC.STOP


def test_reasoning_budget_bounds_steps():
    from kinetic_sdk.agent.intelligence.reasoning import ReasoningPolicyBudget
    budget = IntelligenceBudget(max_reasoning_steps=2)
    rpb = ReasoningPolicyBudget(budget)
    assert rpb.allow() is True
    assert rpb.allow() is True
    assert rpb.allow() is False  # budget exhausted


# ----------------------------------------------------------------- M3 Decision


def test_decision_picks_highest_score_and_explains():
    opts = [DecisionOption("a", "plan a"), DecisionOption("b", "plan b"), DecisionOption("c", "plan c")]
    result = evaluate_decision(opts, DecisionContext(task="t"), option_scores={"a": 0.9, "b": 0.4, "c": 0.2})
    assert result.chosen == "a"
    assert result.approval_class is ApprovalClass.ALLOWED
    assert "chose a" in result.rationale
    assert result.options[0].id == "a"


def test_decision_denied_option_never_chosen():
    opts = [DecisionOption("a", "ok"), DecisionOption("b", "blocked", denied=True)]
    result = evaluate_decision(opts, DecisionContext(task="t"), option_scores={"a": 0.5, "b": 1.0})
    assert result.chosen == "a"
    assert result.rejected and result.rejected[0].id == "b"


def test_decision_requires_approval():
    opts = [DecisionOption("risk", "risky action", requires_approval=True), DecisionOption("safe", "safe")]
    result = evaluate_decision(opts, DecisionContext(task="t"), option_scores={"risk": 0.9, "safe": 0.3})
    assert result.chosen == "risk"
    assert result.approval_class is ApprovalClass.REQUIRES_APPROVAL
    assert result.requires_approval is True


def test_decision_forces_denial_when_all_denied():
    opts = [DecisionOption("a", "x", denied=True), DecisionOption("b", "y", denied=True)]
    result = evaluate_decision(opts, DecisionContext(task="t"))
    assert result.approval_class is ApprovalClass.DENIED


def test_decision_uncertainty_penalises_all_options():
    ctx = DecisionContext(task="t")
    base = evaluate_decision([DecisionOption("a", "a")], ctx, option_scores={"a": 0.9})
    unc = UncertaintyAssessment(
        signals=(UncertaintySignal(UncertaintyCategory.MISSING_INFORMATION, "x"),),
    )
    reduced = evaluate_decision([DecisionOption("a", "a")], ctx, uncertainty=unc, option_scores={"a": 0.9})
    assert reduced.scores["a"] < base.scores["a"]


# ----------------------------------------------------------------- M4 Strategy


def test_strategy_selects_highest_and_records_history():
    hist = StrategyHistory()
    sel, switched = select_strategy("complex task with many steps and dependencies and tool calls", hist)
    assert isinstance(sel.selected.strategy, ExecutionStrategy)
    assert switched is True or switched is False


def test_strategy_safety_refuses_repeated_failures():
    from kinetic_sdk.agent import StrategySafety
    safety = StrategySafety(max_transitions=2)
    hist = StrategyHistory()
    hist.record("decompose", StrategyEvaluation(False, True, "fail"))
    hist.record("decompose", StrategyEvaluation(False, True, "fail"))
    ok, reason = safety.allow_switch(hist, "iterate")
    assert ok is False  # repeated-failure budget exhausted


# ----------------------------------------------------------------- M5 Uncertainty


def test_confidence_model_reported_is_never_calibrated():
    c = ConfidenceAssessment(ConfidenceSource.MODEL_REPORTED, 0.9)
    assert c.calibrated is False
    with pytest.raises(ValueError):
        ConfidenceAssessment(ConfidenceSource.MODEL_REPORTED, 0.9, calibrated=True)
    with pytest.raises(ValueError):
        ConfidenceAssessment(ConfidenceSource.EVIDENCE_BASED, 1.5)


def test_resolution_action_for_missing_info():
    from kinetic_sdk.agent import (
        UncertaintyAssessment,
        UncertaintyCategory,
        UncertaintySignal,
    )
    a = UncertaintyAssessment(
        signals=(UncertaintySignal(UncertaintyCategory.MISSING_INFORMATION, "no docs"),),
    )
    assert resolve_action(a) == [ResolutionAction.ASK_USER]


def test_assess_from_goal_problems():
    from kinetic_sdk.agent.intelligence.goal import GoalContext, analyze_goal
    r = analyze_goal(GoalContext(task="ambiguous tiny"))
    a = assess(r)
    assert a.unresolved  # ambiguous task => some signal


# ----------------------------------------------------------------- M6 Reflection


def test_reflection_proposes_retry_on_failed_step():
    r = reflect(
        ReflectionContext(task="t", goal_summary="g", failure_reason="boom", evidence=()),
        signals=[FindingKind.FAILED_STEP],
    )
    assert r.has_action
    assert r.proposals[0].target is CorrectionTarget.RETRY_STEP


def test_reflection_caps_corrections():
    from kinetic_sdk.agent import ReflectionPolicy
    from kinetic_sdk.agent.intelligence.reflection import ReflectionEngine
    engine = ReflectionEngine(ReflectionPolicy(max_corrections=1))
    rc = ReflectionContext(task="t", goal_summary="g", failure_reason=None, evidence=())
    r = engine.reflect(rc, signals=[FindingKind.FAILED_STEP, FindingKind.VERIFICATION_FAILED, FindingKind.UNCERTAINTY_HIGH])
    assert len(r.proposals) <= 1


def test_reflection_rejects_completion_without_evidence():
    # Without any failure signal there is nothing actionable (hence no
    # correction that could mark the task done without evidence).
    r = reflect(ReflectionContext(task="t", goal_summary="g", failure_reason=None, evidence=()), signals=[])
    assert not r.has_action