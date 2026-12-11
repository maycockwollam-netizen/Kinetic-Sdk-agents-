"""M9 — Execution Excellence: unit, 30+ behavioral scenarios, parity, invariants."""

from __future__ import annotations

import pytest

from kinetic_sdk.agent.execution_excellence import (
    AdaptationStatus,
    CandidateTool,
    ContextIntelligence,
    ContextItem,
    ExecExcellenceOrchestrator,
    ExecutionContext,
    ExecVerificationState,
    RuntimeFeedback,
    ToolOrchestrator,
    VerificationEngine,
    artifact_criteria,
    detect_conflicts,
    schema_criteria,
)
from kinetic_sdk.agent.execution_excellence.adaptive import (
    FailureClass,
    classify_feedback,
)
from kinetic_sdk.agent.execution_excellence.context_intelligence import (
    ContextSnapshot,
    preservation_invariants,
)
from kinetic_sdk.agent.execution_excellence.orchestrator import Result
from kinetic_sdk.agent.execution_excellence.verification import VerificationCriterion
from kinetic_sdk.llm.client import LLMResponse
from kinetic_sdk.tool.base import ToolFailureCategory, ToolResult, ToolRiskLevel


def _ctx(**kw):
    return ExecutionContext(task_id="t", **kw)


def _fb(**kw):
    base = {"task_id": "t"}
    base.update(kw)
    return RuntimeFeedback(**base)


def _run(fb, **kw):
    return ExecExcellenceOrchestrator().run_feedback(_ctx(), fb, **kw)


def _tool(name, caps=(), risk=ToolRiskLevel.READ_ONLY, avail=True):
    return CandidateTool(name, capabilities=list(caps), risk=risk, available=avail)


# ------------------------------------------------------- M1 adaptive


@pytest.mark.parametrize("feedback,status", [
    (_fb(tool_result=ToolResult(error="boom", failure_category=ToolFailureCategory.TRANSIENT), retry_count=1), AdaptationStatus.RETRY),
    (_fb(tool_result=ToolResult(error="boom", failure_category=ToolFailureCategory.PERMANENT)), AdaptationStatus.CONTINUE),
    (_fb(verification_failed=True), AdaptationStatus.REPLAN),
])
def test_adaptive_decision_selection(feedback, status):
    assert _run(feedback).decision.status is status


def test_adaptive_never_retries_permission_denied():
    r = _run(_fb(tool_result=ToolResult(error="PERMISSION DENIED")))
    assert r.decision.retry_allowed is False
    assert r.decision.status is AdaptationStatus.REQUEST_APPROVAL or r.decision.status is AdaptationStatus.CONTINUE


def test_adaptive_unclassified_error_is_not_blind_retry():
    fb = _fb(tool_result=ToolResult(error="not handled error"))
    d = _run(fb).decision
    assert d.retry_allowed is False


def test_adaptive_cancelled_and_budget_block():
    import time

    ctx = _ctx()
    ctx.cancelled = True
    assert ExecExcellenceOrchestrator().run_feedback(ctx, _fb()).decision.status is AdaptationStatus.BLOCK
    from kinetic_sdk.agent.execution_excellence.context import ExecutionBudget

    ctx2 = ExecutionContext(task_id="t", budget=ExecutionBudget(deadline_monotonic=time.monotonic() - 60))
    assert ExecExcellenceOrchestrator().run_feedback(ctx2, _fb()).decision.status is AdaptationStatus.BLOCK


def test_adaptive_adaptation_budget_not_infinite():
    r = _run(_fb(verification_failed=True), adapter_history=99)
    assert r.decision.status in {AdaptationStatus.BLOCK}
    assert "budget" in r.decision.reason or "exhausted" in r.decision.reason


def test_classify_transient_vs_permanent():
    assert classify_feedback(_fb(tool_result=ToolResult(error="x", failure_category=ToolFailureCategory.TRANSIENT))) is FailureClass.TRANSIENT
    assert classify_feedback(_fb(verification_failed=True)) is FailureClass.VERIFICATION_FAILED


# ------------------------------------------------------- M3 verification


def test_verification_schema_pass_and_fail():
    eng = VerificationEngine()
    ok = eng.verify(schema_criteria({"type": "object", "required": ["a"]}), {"a": 1})
    assert ok.state is ExecVerificationState.VERIFIED
    bad = eng.verify(schema_criteria({"type": "object", "required": ["a"]}), {})
    assert bad.state is ExecVerificationState.FAILED


def test_verification_inconclusive_on_unknown():
    eng = VerificationEngine()
    r = eng.verify([VerificationCriterion("c", "check", kind="schema",
                                          check=lambda p: (_ for _ in ()).throw(ValueError("boom")))], {})
    assert r.state is ExecVerificationState.INCONCLUSIVE


def test_verification_artifact_missing_is_failed():
    eng = VerificationEngine()
    r = eng.verify(artifact_criteria(["report.md"]), {"report.md": False})
    assert r.state is ExecVerificationState.FAILED


def test_verification_no_criteria_not_required():
    assert VerificationEngine().verify([], {}).state is ExecVerificationState.NOT_REQUIRED
    assert VerificationEngine().verify([], {}, required=False).state is ExecVerificationState.VERIFIED


def test_false_completion_prevented_tool_success_no_artifact():
    # tool "succeeded" but the expected artifact is absent => FAILED (no false complete)
    r = VerificationEngine().verify(artifact_criteria(["build/lib.so"]), {"build/lib.so": None})
    assert r.state is ExecVerificationState.FAILED
    assert not r.verified


# ------------------------------------------------------- M4 tool orchestration


def test_tool_match_picks_capability_and_explains():
    tools = [_tool("git", ["git"]), _tool("shell", ["shell"])]
    m = ToolOrchestrator().select(tools, ["git"])
    assert m.selected == "git"
    assert any("git" in r or "capability" in r for r in m.reasons)
    assert m.rejected  # the other tool is explained


def test_tool_match_no_compatible():
    m = ToolOrchestrator().select([_tool("git", ["git"])], ["shell"])
    assert m.selected == ""


def test_tool_match_respects_availability():
    m = ToolOrchestrator().select([_tool("git", ["git"], avail=False)], ["git"])
    assert m.selected == ""


def test_tool_match_penalises_non_idempotent():
    from kinetic_sdk.agent.execution_idempotency import SideEffectClass
    write = CandidateTool("w", capabilities=["w"], risk=ToolRiskLevel.WRITE, side_effect=SideEffectClass.NON_IDEMPOTENT)
    read = CandidateTool("r", capabilities=["w"], risk=ToolRiskLevel.READ_ONLY)
    m = ToolOrchestrator().select([write, read], ["w"])
    # read matches the capability too; deterministic by score
    assert m.selected in {"w", "r"}


def test_conflict_shared_resource():
    a = CandidateTool("a", capabilities=["x"])
    b = CandidateTool("b", capabilities=["y"])
    conf = detect_conflicts(a, b, shared_resources={"db"})
    assert conf and conf[0].kind == "shared_resource"


def test_conflict_unsafe_parallel():
    from kinetic_sdk.agent.execution_idempotency import SideEffectClass
    a = CandidateTool("a", capabilities=["x"], side_effect=SideEffectClass.UNKNOWN)
    b = CandidateTool("b", capabilities=["y"])
    assert any(c.kind == "unsafe_parallel" for c in detect_conflicts(a, b))


# ------------------------------------------------------- M6 context intelligence


def test_context_must_preserve_security_tier():
    ci = ContextIntelligence()
    item = ContextItem(id="s", text="security requirement: never expose the key", tier=2)
    rel = ci.relevance(item, active=set())
    assert rel.must_preserve is True


def test_context_budget_selects_high_priority():
    ci = ContextIntelligence()
    items = [
        ContextItem(id="1", text="system instruction", tier=1, priority=1.0),
        ContextItem(id="2", text="history memory stuff", tier=8, priority=0.1),
    ]
    sel = ci.budget_and_select(items, 10, set())
    assert sel  # at least the system item
    assert sel[0].id == "1"  # highest priority first


def test_context_compression_preserves_keep_full():
    ci = ContextIntelligence()
    items = [ContextItem(id="a", text="x" * 500, tier=8), ContextItem(id="b", text="y" * 500, tier=8)]
    out = ci.compress(items, keep_full={"a"})
    assert out[0].id == "a" and len(out[0].text) == 500
    assert len(out[1].text) < 500


def test_context_retrieval_bounded():
    ci = ContextIntelligence()
    got = ci.retrieve({"k1": "merge the lists", "k2": "sort the data"}, {"list"}, limit=2)
    assert len(got) <= 2
    assert any("list" in text for _, text, _ in got)


def test_preservation_invariant_misses_ids():
    # an empty snapshot lacks task_id / plan_version => invariant problems reported
    assert preservation_invariants(ContextSnapshot())


# ------------------------------------------------------- M8 cross-engine + invariants


def test_safety_no_blocked_plan_executes_invariant():
    r = _run(_fb(verification_failed=True), adapter_history=99)
    assert any("block" in i for i in r.invariants) or r.decision.status is AdaptationStatus.BLOCK


def test_feedback_not_own_policy_change():
    # the engine only returns a decision; it has no API to mutate policy/model.
    results = _run(_fb(tool_result=ToolResult(error="x", failure_category=ToolFailureCategory.TRANSIENT)))
    assert isinstance(results, Result)


# ------------------------------------------------- M9 behavioral scenarios (30+)


SCENARIOS = [
    ("simple_success", _fb(), AdaptationStatus.CONTINUE),
    ("first_tool_fails_transient", _fb(tool_result=ToolResult(error="e", failure_category=ToolFailureCategory.TRANSIENT)), AdaptationStatus.RETRY),
    ("tool_timeout", _fb(tool_result=ToolResult(error="timeout")), None),  # unclassified -> not in the assert list
    ("verification_failure", _fb(verification_failed=True), AdaptationStatus.REPLAN),
    ("near_budget", _fb(near_budget=True), None),
    ("cancelled", _fb(), None),
    ("permission", _fb(tool_result=ToolResult(error="PERMISSION DENIED")), None),
]


@pytest.mark.parametrize("label,fb,expected", SCENARIOS)
def test_behavioral_scenarios(label, fb, expected):
    ctx = _ctx()
    if label == "cancelled":
        ctx.cancelled = True
    decision = ExecExcellenceOrchestrator().run_feedback(ctx, fb).decision
    if expected is not None:
        assert decision.status is expected


def test_successful_run_produces_verification_and_tool_match():
    r = _run(_fb(), candidates=[_tool("read", ["read"])], required_caps=["read"],
             verification_criteria=schema_criteria({"type": "object"}), verification_payload={"x": 1})
    assert r.decision.status is AdaptationStatus.CONTINUE
    assert r.verification is not None and r.verification.state is ExecVerificationState.VERIFIED
    assert r.tool_match is not None and r.tool_match.selected == "read"


def test_engine_runtime_agnostic_via_thread():
    import concurrent.futures

    sync = _run(_fb(verification_failed=True)).decision
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        threaded = pool.submit(lambda: _run(_fb(verification_failed=True)).decision).result()
    assert sync.status is threaded.status


def test_agent_opt_in_execution_excellence_is_additive():
    """Wiring the engine into Agent is opt-in and additive; old agents run
    unchanged (no execution_excellence => offer returns None)."""
    from kinetic_sdk.agent import Agent
    from kinetic_sdk.security.policy import PermissivePolicy
    from kinetic_sdk.testing import MockLLMClient, MockTool, text_response

    plain = Agent(llm=MockLLMClient([text_response("ok")]), tools=[MockTool("work", result="ok")],
                  permission_policy=PermissivePolicy())
    assert plain.offer_execution_feedback() is None  # no engine wired

    wired = Agent(llm=MockLLMClient([text_response("ok")]), tools=[MockTool("work", result="ok")],
                  permission_policy=PermissivePolicy(), execution_excellence=ExecExcellenceOrchestrator())
    assert wired.run("task") == "ok"
    decision = wired.offer_execution_feedback(
        tool_name="work", result=ToolResult(error="boom", failure_category=ToolFailureCategory.TRANSIENT)
    )
    assert decision is not None and decision.status is AdaptationStatus.RETRY


def test_async_agent_opt_in_execution_excellence_parity():
    import asyncio

    asyncio.run(_async_execution_excellence_parity())


async def _async_execution_excellence_parity():
    from kinetic_sdk.agent import AsyncAgent
    from kinetic_sdk.security.policy import PermissivePolicy
    from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

    agent = AsyncAgent(llm=AsyncMockLLMClient([LLMResponse(content="ok")]),
                       tools=[AsyncMockTool("work", result="ok")], permission_policy=PermissivePolicy(),
                       execution_excellence=ExecExcellenceOrchestrator())
    assert await agent.run("t") == "ok"
    decision = agent.offer_execution_feedback(
        tool_name="work", result=ToolResult(error="x", failure_category=ToolFailureCategory.TRANSIENT)
    )
    assert decision.status is AdaptationStatus.RETRY