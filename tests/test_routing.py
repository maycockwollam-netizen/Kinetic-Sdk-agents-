"""Tests for the intelligent model router (Phase 2)."""

from __future__ import annotations

import math

import pytest

from kinetic_sdk.provider.catalog import ModelInfo
from kinetic_sdk.provider.profiles import ProviderProfile
from kinetic_sdk.routing import (
    CostGuard,
    ModelRouter,
    RouterError,
    RoutingMode,
    classify_task_type,
    estimate_cost,
)
from kinetic_sdk.routing.cost import is_usable_price
from kinetic_sdk.routing.router import Candidate, TaskType


def _profile(name, provider="OpenAI", model=None, api_base=None):
    return ProviderProfile(name=name, provider=provider, model=model or f"{name}-model")


def _meta(model_id, provider="OpenAI", ctx=None, tool=None, vision=None, inp=None, out=None, reasoning=None, streaming=True):
    return ModelInfo(
        id=model_id, provider=provider, context_window=ctx, tool_calling=tool,
        vision=vision, input_price_per_mtok=inp, output_price_per_mtok=out,
        reasoning=reasoning, streaming=streaming,
    )


def test_classify_task_types():
    cases = {
        "what is 2+2?": TaskType.SIMPLE_QA,
        "implement a sorting function": TaskType.CODING,
        "why does this crash with a traceback?": TaskType.DEBUGGING,
        "explain the repository structure": TaskType.REPOSITORY_ANALYSIS,
        "design the schema and system design": TaskType.ARCHITECTURE,
        "plan the rollout milestones": TaskType.PLANNING,
        "run the tests in a docker container": TaskType.TOOL_HEAVY,
        "summarize the whole repository": TaskType.LONG_CONTEXT,
    }
    for text, expected in cases.items():
        assert classify_task_type(text) is expected, text


def test_manual_mode_has_priority():
    cheap = Candidate(_profile("cheap", model="gpt-4o-mini"), _meta("gpt-4o-mini", inp=0.15, out=0.6))
    best = Candidate(_profile("best", "Anthropic", model="claude-3"), _meta("claude-3", ctx=200000, tool=True))
    router = ModelRouter([cheap, best], mode=RoutingMode.MANUAL, manual_override="best")
    decision = router.select("write a complex system design")
    assert decision.model == "claude-3"
    assert decision.profile.name == "best"

    router2 = ModelRouter([cheap], mode=RoutingMode.MANUAL)
    assert router2.select("hi").needs_confirmation is True


def test_manual_unknown_raises():
    router = ModelRouter([Candidate(_profile("a"), _meta("m"))], mode=RoutingMode.MANUAL, manual_override="nope")
    with pytest.raises(RouterError):
        router.select("hi")


def test_cost_mode_picks_cheapest_and_falls_back():
    cheap = Candidate(_profile("cheap", model="gpt-4o-mini"), _meta("gpt-4o-mini", inp=0.15, out=0.6))
    pricey = Candidate(_profile("pricey", "Anthropic", model="opus"), _meta("opus", inp=15.0, out=75.0))
    router = ModelRouter([pricey, cheap], mode=RoutingMode.COST_OPTIMIZED)
    decision = router.select("sum these numbers")
    assert decision.model == "gpt-4o-mini"
    assert "cost" in decision.reason

    # no trustable pricing -> ordered fallback, honest reason
    no_price = Candidate(_profile("np"), _meta("np-model"))
    router2 = ModelRouter([no_price], mode=RoutingMode.COST_OPTIMIZED)
    decision2 = router2.select("x")
    assert decision2.model == "np-model"
    assert "no trustable pricing" in decision2.reason


def test_performance_mode_uses_capabilities():
    weak = Candidate(_profile("weak"), _meta("weak", tool=False, ctx=4000))
    strong = Candidate(_profile("strong", "Anthropic", model="claude-3"), _meta("claude-3", ctx=200000, tool=True, vision=True))
    router = ModelRouter([weak, strong], mode=RoutingMode.PERFORMANCE)
    decision = router.select("design a system")
    assert decision.model == "claude-3"


def test_balanced_uses_both_capability_and_cost():
    capable = Candidate(_profile("capable", model="gpt-4o"), _meta("gpt-4o", tool=True, ctx=128000, inp=2.5, out=10.0))
    cheap_simple = Candidate(_profile("cheap", model="gpt-4o-mini"), _meta("gpt-4o-mini", tool=True, ctx=128000, inp=0.15, out=0.6))
    router = ModelRouter([capable, cheap_simple], mode=RoutingMode.BALANCED)
    decision = router.select("write a function")
    assert decision.model in ("gpt-4o", "gpt-4o-mini")

    # insufficient metadata -> ordered fallback
    unknown = Candidate(_profile("u"), _meta("u-model"))
    router2 = ModelRouter([unknown], mode=RoutingMode.BALANCED)
    assert router2.select("x").model == "u-model"


def test_auto_selects_mode_by_task_type():
    cheap = Candidate(_profile("a"), _meta("a-model", inp=0.1, out=0.2))
    perf = Candidate(_profile("p", "Anthropic", model="claude-3"), _meta("claude-3", tool=True, ctx=200000))
    router = ModelRouter([cheap, perf], mode=RoutingMode.AUTO)
    assert router.select("sum these numbers").model == "a-model"     # simple -> cost
    assert router.select("design the whole architecture").model == "claude-3"  # arch -> performance


def test_no_candidates_raises():
    router = ModelRouter(mode=RoutingMode.AUTO)
    with pytest.raises(RouterError):
        router.select("hi")


# --- cost guard ------------------------------------------------------------

def test_is_usable_price_rejects_bad_values():
    assert is_usable_price(1.5)
    assert is_usable_price(0)
    assert not is_usable_price(None)
    assert not is_usable_price(math.nan)
    assert not is_usable_price(math.inf)
    assert not is_usable_price(-3)


def test_estimate_cost_untrusted_without_pricing():
    meta = _meta("m", ctx=128000)
    estimate = estimate_cost(meta, 1000, 1000)
    assert estimate.trusted is False
    assert estimate.cost_usd == 0.0


def test_cost_guard_hard_and_missing_data():
    guard = CostGuard(max_cost_usd=1.0, max_tokens=10_000)
    guard.record(5000, 1000, 0.5)
    assert guard.exceeded() is False
    guard.record(0, 0, math.nan)   # bad data must not corrupt the total
    guard.record(0, 0, -5)
    assert guard.total_cost == 0.5
    guard.record(6000, 0, 0.0)
    assert guard.exceeded() is True          # token budget exceeded
    assert guard.would_exceed(100, 100, 0.6) is True  # would bust cost

    guard2 = CostGuard()
    guard2.record(10, 10, math.nan)
    assert guard2.total_cost == 0.0
    assert guard2.exceeded() is False


def test_cost_guard_rejects_bad_budget():
    with pytest.raises(ValueError):
        CostGuard(max_cost_usd=math.nan)
    with pytest.raises(ValueError):
        CostGuard(max_cost_usd=-1)


# --- P7 routing metrics + benchmark -----------------------------------------

def test_routing_metrics_counts_and_rates():
    from kinetic_sdk.observability.routing_metrics import RoutingMetrics

    metrics = RoutingMetrics()
    router = ModelRouter(
        [Candidate(_profile("a", model="gpt-4o-mini"), _meta("gpt-4o-mini", inp=0.1, out=0.2))],
        mode=RoutingMode.COST_OPTIMIZED,
    )
    metrics.record(router.select("sum"), success=True)
    metrics.record(router.select("count"), success=False)
    metrics.record(None)  # unroutable
    metrics.record_cost(0.001)
    metrics.record_cost(float("nan"))  # ignored
    metrics.record_latency(1.5)
    snapshot = metrics.snapshot()
    assert snapshot["routing_attempts"] == 3
    assert snapshot["outcomes"]["success"] == 1
    assert snapshot["outcomes"]["failure"] == 1
    assert snapshot["avg_cost_usd"] == pytest.approx(0.001)
    assert snapshot["avg_latency_s"] == pytest.approx(1.5)
    assert metrics.success_rate() == 0.5


def test_evaluate_routing_accuracy():
    from kinetic_sdk.observability.routing_metrics import evaluate_routing

    cheap = Candidate(_profile("a", model="gpt-4o-mini"), _meta("gpt-4o-mini", inp=0.1, out=0.2))
    perf = Candidate(_profile("p", "Anthropic", model="claude"), _meta("claude", tool=True, ctx=200000))
    router = ModelRouter([cheap, perf], mode=RoutingMode.AUTO)
    cases = [
        ("sum these numbers", "cost_optimized"),
        ("what is the capital?", "cost_optimized"),
        ("design the architecture", "performance"),
    ]
    report = evaluate_routing(router, cases)
    assert report["total"] == 3
    assert report["correct"] == 3
    assert report["accuracy"] == 1.0
    assert "cost_optimized" in report["per_mode"]
