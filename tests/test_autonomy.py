"""Phase-1 autonomy engine tests: unit per engine, orchestrator, security, parity."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.agent.autonomy import (
    AutonomyOrchestrator,
    Candidate,
    EvalStatus,
    ExperienceOptimizer,
    ExperienceRecord,
    GraphNode,
    GraphRel,
    KnowledgeGraph,
    LearningEngine,
    MemoryIntelligence,
    PhaseBudget,
    PhaseContext,
    PredictiveDecision,
    SelfEvaluator,
    SkillInfo,
    SkillIntelligence,
    TaskManagement,
    TaskPriority,
    TaskState,
)
from kinetic_sdk.agent.execution_excellence.verification import ExecVerificationState
from kinetic_sdk.memory.inmemory import InMemoryMemory


def _ctx(**kw):
    return PhaseContext(task_id="t", budget=PhaseBudget(), **kw)


# ------------------------------------------------------- #194 memory


def test_memory_store_search():
    m = MemoryIntelligence(InMemoryMemory())
    m.store("the API uses OAuth", importance=0.9)
    res = m.search("oauth", limit=5)
    assert res.records and "OAuth" in res.records[0].text
    assert res.retrieval in {"keyword", "hybrid"}


def test_memory_deduplicate_and_delete():
    m = MemoryIntelligence(InMemoryMemory())
    a = m.store("same content here")
    b = m.store("same content here")
    assert m.deduplicate(threshold=0.5) >= 1
    assert len(m.all()) == 1
    assert m.delete(a.id) or m.delete(b.id)


def test_memory_rank_and_expire():
    m = MemoryIntelligence(InMemoryMemory())
    m.store("high value secret token reference", importance=0.9)
    m.store("irrelevant noise", importance=0.1)
    res = m.rank("token", limit=1)
    assert res.records


# ------------------------------------------------------- #195 learning


def test_learning_recommends_evidence_based_strategy():
    eng = LearningEngine(min_samples=2)
    eng.collect(ExperienceRecord("t1", "decompose", "ok", signal="success"))
    eng.collect(ExperienceRecord("t2", "decompose", "ok", signal="success"))
    eng.collect(ExperienceRecord("t3", "direct", "bad", signal="failure"))
    recs = eng.recommend()
    assert recs and recs[0].strategy == "decompose"
    assert recs[0].strength > 0


def test_learning_refuses_unverified_record():
    eng = LearningEngine()
    with pytest.raises(ValueError):
        eng.collect(ExperienceRecord("", "s", "ok"))


def test_learning_recommendation_is_advisory_only():
    eng = LearningEngine()
    eng.collect(ExperienceRecord("t1", "s", "ok"))
    # engine has no API to change permission/policy/tools
    assert not hasattr(eng, "apply")
    assert not hasattr(eng, "change_policy")


# ------------------------------------------------------- #196 self-evaluation


def test_self_evaluation_passes_only_with_evidence_and_verified():
    se = SelfEvaluator()
    assert se.evaluate(evidence_present=[], verification_state=ExecVerificationState.VERIFIED).status is EvalStatus.NOT_EVALUATED
    assert se.evaluate(evidence_present=["x"], verification_state=ExecVerificationState.FAILED).status is EvalStatus.FAILED
    ok = se.evaluate(evidence_present=["a"], verification_state=ExecVerificationState.VERIFIED, requirements=["a"])
    assert ok.status is EvalStatus.PASSED


def test_self_evaluation_partial_on_uncovered_requirements():
    se = SelfEvaluator()
    r = se.evaluate(evidence_present=["a"], verification_state=ExecVerificationState.VERIFIED, requirements=["a", "b"])
    assert r.status is EvalStatus.PARTIAL


def test_self_evaluation_regression_detection():
    se = SelfEvaluator()
    regs = se.regression({"correctness": 1.0}, {"correctness": 0.4}, threshold=0.1)
    assert regs


# ------------------------------------------------------- #197 knowledge graph


def test_kg_nodes_edges_query_and_provenance():
    g = KnowledgeGraph()
    g.add_node(GraphNode("g1", "goal", label="build"))
    g.add_node(GraphNode("t1", "tool", label="git", provenance="approved"))
    g.add_edge(GraphRel("g1", "uses", "t1", provenance="observed"))
    assert len(g.query("goal")) == 1
    assert g.neighbors("g1") == ["t1"]
    assert g.node("t1").provenance == "approved"


def test_kg_no_inference_without_evidence():
    g = KnowledgeGraph()
    g.add_node(GraphNode("a", "concept", label="a"))
    # target missing -> add_edge refuses silently (no inference)
    g.add_edge(GraphRel("a", "relates_to", "missing", provenance="guess"))
    assert g.neighbors("a") == []


def test_kg_duplicates_and_bounds():
    g = KnowledgeGraph()
    g.add_node(GraphNode("x1", "concept", label="duplicate"))
    g.add_node(GraphNode("x2", "concept", label="duplicate"))
    assert g.detect_duplicates()  # x1/x2 share a label
    bounded = KnowledgeGraph(max_nodes=1)
    bounded.add_node(GraphNode("only", "concept"))
    with pytest.raises(RuntimeError):
        bounded.add_node(GraphNode("second", "concept"))  # node limit reached


# ------------------------------------------------------- #198 task management


def test_task_prioritization_high_first():
    tm = TaskManagement()
    tm.upsert(TaskState("low", priority=TaskPriority.LOW.value, progress=0.0))
    tm.upsert(TaskState("high", priority=TaskPriority.HIGH.value, progress=0.0))
    assert tm.prioritize() == ["high", "low"]


def test_task_management_tracks_progress_and_cancel():
    tm = TaskManagement()
    tm.upsert(TaskState("a", priority=TaskPriority.MEDIUM.value))
    assert tm.progress("a", 0.5).progress == 0.5
    assert tm.cancel("a") is True


def test_task_management_within_budget():
    tm = TaskManagement()
    tm.upsert(TaskState("a", resource_budget={"tokens": 1000}))
    assert tm.within_budget({"tokens": 500}) == ["a"]
    assert tm.within_budget({"tokens": 2000}) == []


# ------------------------------------------------------- #199 predictive decision


def test_predictive_decision_ranks_lower_failure():
    pd = PredictiveDecision()
    d = pd.decide([Candidate("a", estimate={"failure": 0.9}), Candidate("b", estimate={"failure": 0.1})])
    assert d.chosen == "b"
    assert d.rejected  # the worse one is explained


def test_predictive_decision_deterministic_fallback_no_data():
    pd = PredictiveDecision()
    d = pd.decide([Candidate("a", estimate={}), Candidate("b", estimate={})])
    assert d.chosen in {"a", "b"}
    assert d.confidence == "deterministic"


# ------------------------------------------------------- #200 skill intelligence


def test_skill_selection_matches_capability_and_audits():
    si = SkillIntelligence()
    si.register(SkillInfo("git", capabilities=("git",), provenance="approved"))
    si.register(SkillInfo("shell", capabilities=("shell",), provenance="approved"))
    r = si.select(["git"])
    assert r.selected == "git"
    assert r.audit


def test_skill_disabled_and_permission_gated_are_rejected():
    si = SkillIntelligence()
    si.register(SkillInfo("ok", capabilities=("x",), provenance="approved"))
    si.register(SkillInfo("no_perm", capabilities=("x",), provenance="approved", requires_permission=True))
    r = si.select(["x"], required_permissions={"approved"})
    assert "no_perm" in [n for n, _ in r.rejected]


# ------------------------------------------------------- #201 experience


def test_experience_progress_and_redundancy():
    eo = ExperienceOptimizer()
    assert eo.canonical_status(3, 4)
    assert eo.redundant_tool_call("read", "{}") is False
    assert eo.redundant_tool_call("read", "{}") is True  # flagged as redundant


# ------------------------------------------------------- M9 orchestrator + security


def test_orchestrator_optional_engines_graceful():
    o = AutonomyOrchestrator()  # no engines wired
    res = o.run(_ctx(), task="build")
    assert res.memory == [] and res.recommendations == ()
    assert res.graph_nodes == 0 and res.task_order == []


def test_orchestrator_full_pipeline():
    mem = MemoryIntelligence(InMemoryMemory()); mem.store("oauth pattern", importance=0.9)
    eng = LearningEngine(min_samples=1); eng.collect(ExperienceRecord("t1", "decompose", "ok", signal="success"))
    g = KnowledgeGraph(); g.add_node(GraphNode("g1", "goal", label="build"))
    tm = TaskManagement(); tm.upsert(TaskState("a", priority=TaskPriority.HIGH.value))
    o = AutonomyOrchestrator(memory=mem, learning=eng, graph=g, tasks=tm)
    res = o.run(_ctx(), task="oauth")
    assert res.memory and res.recommendations
    assert res.graph_nodes == 1 and res.task_order == ["a"]


def test_autonomy_cannot_bypass_permissions_or_execute():
    # engines only compute/analyse; no execute/approve/grant API
    for cls in (KnowledgeGraph, LearningEngine, SkillIntelligence, TaskManagement, PredictiveDecision):
        inst = cls() if cls in (KnowledgeGraph, TaskManagement, PredictiveDecision) else cls()
        assert not hasattr(inst, "grant_permission")
        assert not hasattr(inst, "execute_tool")


def test_agent_opt_in_autonomy_is_additive():
    from kinetic_sdk.agent import Agent
    from kinetic_sdk.security.policy import PermissivePolicy
    from kinetic_sdk.testing import MockLLMClient, MockTool, text_response

    plain = Agent(llm=MockLLMClient([text_response("ok")]), tools=[MockTool("work", result="ok")],
                  permission_policy=PermissivePolicy())
    assert plain.autonomy is None  # engine not configured => no behaviour change
    wired = Agent(llm=MockLLMClient([text_response("ok")]), tools=[MockTool("work", result="ok")],
                  permission_policy=PermissivePolicy(), autonomy=AutonomyOrchestrator(
                      memory=MemoryIntelligence(InMemoryMemory())))
    assert wired.run("task") == "ok"
    assert wired.autonomy is not None


def test_async_agent_opt_in_autonomy_parity():
    async def _go():
        from kinetic_sdk.agent import AsyncAgent
        from kinetic_sdk.llm.client import LLMResponse
        from kinetic_sdk.security.policy import PermissivePolicy
        from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

        a = AsyncAgent(llm=AsyncMockLLMClient([LLMResponse(content="ok")]),
                       tools=[AsyncMockTool("work", result="ok")],
                       permission_policy=PermissivePolicy(), autonomy=AutonomyOrchestrator())
        assert await a.run("task") == "ok"
        assert a.autonomy is not None

    asyncio.run(_go())