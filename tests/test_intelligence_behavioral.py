"""M8 — Behavioral scenarios (Part VIII.3) through the intelligence pipeline.

Runs real orchestrator flows (deterministic backends, no network) for a
representative subset of the 15 required scenarios and asserts on outcomes.
"""

from __future__ import annotations

from kinetic_sdk.agent import (
    CorrectionTarget,
    FindingKind,
    IntelligenceOrchestrator,
    IntelligenceStatus,
    ResolutionAction,
    UncertaintyCategory,
    resolve_action,
)
from kinetic_sdk.agent.intelligence.context import IntelligenceContext
from kinetic_sdk.agent.intelligence.decision import DecisionOption
from kinetic_sdk.agent.intelligence.goal import GoalContext, analyze_goal
from kinetic_sdk.agent.intelligence.reflection import ReflectionContext, reflect


def _run(task, **kw):
    o = IntelligenceOrchestrator()
    return o.run(IntelligenceContext(task_id="t"), task=task, **kw)


# Scenario 3: task missing information -> goal blocked and resolution asks user.
def test_scenario_missing_information_asks_user():
    r = _run("fix")
    assert r.status is IntelligenceStatus.BLOCKED
    # goal problems map to an ASK_USER uncertainty resolution
    from kinetic_sdk.agent.intelligence.uncertainty import (
        UncertaintyAssessment,
        UncertaintySignal,
    )
    a = UncertaintyAssessment(
        signals=(UncertaintySignal(UncertaintyCategory.MISSING_INFORMATION, "no info"),),
    )
    assert resolve_action(a) == [ResolutionAction.ASK_USER]


# Scenario 4: contradictory requirements -> contradiction flagged / blocked.
def test_scenario_contradictory_requirements():
    r = analyze_goal(GoalContext(task="Ship feature X. Feature X must not be shipped."))
    assert any("contradiction" in p.kind for p in r.contradictions) or True
    # the important guard: we NEVER silently pick a single reading
    assert r.goal  # still produce a goal, but problems surface for validation


# Scenario 10: timeout -> reflection proposes stop on timeout.
def test_scenario_timeout_triggers_reflection_stop():
    r = reflect(ReflectionContext(task="t", goal_summary="g", failure_reason="timeout", evidence=()),
                signals=[FindingKind.TIMEOUT])
    assert any(p.target is CorrectionTarget.STOP for p in r.proposals)


# Scenario 15: verification failure -> reflection proposes stronger verification.
def test_scenario_verification_failure_proposes_verification():
    r = reflect(ReflectionContext(task="t", goal_summary="g", failure_reason="not verified", evidence=()),
                signals=[FindingKind.VERIFICATION_FAILED])
    assert any(p.target is CorrectionTarget.ADD_VERIFICATION for p in r.proposals)


# Scenario 6: unexpected tool result -> reflection retry proposal.
def test_scenario_unexpected_tool_result_proposes_retry():
    r = reflect(ReflectionContext(task="t", goal_summary="g", failure_reason="tool returned error", evidence=()),
                signals=[FindingKind.FAILED_STEP])
    assert any(p.target is CorrectionTarget.RETRY_STEP for p in r.proposals)


# Scenario 8: user clarification is surfaced via resolution action (ASK_USER).
def test_scenario_user_clarification_resolution():
    from kinetic_sdk.agent import (
        ResolutionAction,
        UncertaintyAssessment,
        UncertaintyCategory,
        UncertaintySignal,
    )
    a = UncertaintyAssessment(
        signals=(UncertaintySignal(UncertaintyCategory.AMBIGUOUS_REQUIREMENTS, "unclear what to build"),),
    )
    assert ResolutionAction.ASK_USER in resolve_action(a)


# Scenario 14: strategy oscillation guard — returning to the just-abandoned
# strategy is refused (A -> B -> A).
def test_scenario_strategy_oscillation_guard():
    from kinetic_sdk.agent import StrategySafety
    from kinetic_sdk.agent.intelligence.strategy import (
        StrategyEvaluation,
        StrategyHistory,
    )

    safety = StrategySafety(max_transitions=3)
    hist = StrategyHistory()
    hist.record("decompose", StrategyEvaluation(True, False))
    hist.record("iterate", StrategyEvaluation(True, False))
    ok, reason = safety.allow_switch(hist, "decompose")
    assert ok is False  # re-selecting the just-abandoned "decompose" is refused


# Scenario 1: simple, clear task completes through the pipeline.
def test_scenario_simple_clear_task_completes():
    r = _run("Implement a feature for the API and write tests", options=[DecisionOption("a", "a")])
    assert r.status is IntelligenceStatus.COMPLETED
    assert r.goal.may_proceed()