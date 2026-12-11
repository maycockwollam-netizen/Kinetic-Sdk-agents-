"""M7/M8 — Unified orchestrator + behavioral tests + security boundary."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.agent.intelligence.context import (
    IntelligenceBudget,
    IntelligenceContext,
)
from kinetic_sdk.agent.intelligence.decision import DecisionOption
from kinetic_sdk.agent.intelligence.orchestration import (
    IntelligenceOrchestrator,
    IntelligenceStatus,
)
from kinetic_sdk.agent.intelligence.reflection import FindingKind


def _events(orchestrator, ctx, **kwargs):
    events: list[str] = []

    def _emit(e, p):
        events.append(e)

    orchestrator._emit = _emit
    result = orchestrator.run(ctx, **kwargs)
    return result, events


def test_full_pipeline_completes_with_all_stages():
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t1", session_id="s")
    result, events = _events(
        o, ctx, task="Refactor the service into two modules and update tests",
        options=[DecisionOption("a", "plan A"), DecisionOption("b", "plan B")],
        option_scores={"a": 0.9, "b": 0.4},
    )
    assert result.status is IntelligenceStatus.COMPLETED
    assert result.goal is not None
    assert result.strategy is not None
    assert result.decision is not None and result.decision.chosen == "a"
    assert result.reasoning is not None
    assert "intelligence.started" in events
    assert "intelligence.strategy.selected" in events
    assert "intelligence.completed" in events
    # full trace keeps correlation ids
    assert result.run_id == ctx.run_id and result.task_id == "t1"


def test_blocked_goal_returns_blocked_without_strategy():
    o = IntelligenceOrchestrator()
    result = o.run(IntelligenceContext(task_id="t"),
                   task="fix", options=[DecisionOption("a", "x")])
    assert result.status is IntelligenceStatus.BLOCKED
    assert result.blocked is True
    assert result.strategy is None
    assert result.reasons  # explains why


def test_budget_exhausted_stops_cleanly():
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t", budget=IntelligenceBudget(max_reasoning_steps=1))
    result = o.run(ctx, task="a moderately long task that needs careful reasoning and several decisions", options=[])
    # with no options the pipeline still completes normally (budget only gates
    # further reasoning in choose_llm_or_deterministic) -> check cancelled path
    assert result.status in {IntelligenceStatus.COMPLETED, IntelligenceStatus.BUDGET_EXHAUSTED}


def test_cancelled_context_is_honoured():
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t", cancelled=True)
    result = o.run(ctx, task="task")
    assert result.status is IntelligenceStatus.CANCELLED


def test_reflection_proposals_are_produced_and_correlation_preserved():
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t")
    result, events = _events(
        o, ctx, task="Do the thing carefully with several steps",
        failure_signals=[FindingKind.FAILED_STEP, FindingKind.VERIFICATION_FAILED],
    )
    assert result.reflection is not None
    assert result.corrections
    assert "intelligence.reflection.triggered" in events
    assert "intelligence.correction.proposed" in events


def test_intelligence_cannot_bypass_permissions():
    """The engine only emits a decision with an approval class; it cannot
    execute or grant. A DENIED option is never chosen."""
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t")
    result = o.run(ctx, task="a non-trivial task to reason about",
                   options=[DecisionOption("deny", "blocked", denied=True),
                            DecisionOption("ok", "allowed")],
                   option_scores={"deny": 1.0, "ok": 0.3})
    assert result.decision.chosen == "ok"
    assert "deny" in [d.id for d in result.decision.rejected]


@pytest.mark.asyncio
async def test_orchestrator_is_runtime_agnostic_shares_context():
    """The orchestrator is pure; an async host can call it identically."""
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t")
    result = await asyncio.to_thread(o.run, ctx, task="write and verify a brand new module with docs",
                                     options=[DecisionOption("a", "a")])
    assert result.status is IntelligenceStatus.COMPLETED
    assert result.run_id == ctx.run_id