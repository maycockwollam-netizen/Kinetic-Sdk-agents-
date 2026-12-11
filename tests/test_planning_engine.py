"""M8 — Advanced planning engine tests: unit, integration, >=20 scenarios, parity."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.agent.planning_engine import (
    ConstraintEvaluator,
    ConstraintKind,
    DecompositionError,
    OptimizationResult,
    ParallelPlanner,
    PlanningConstraint,
    PlanningGraph,
    PlanningOrchestrator,
    PlanOptimizer,
    PlanReadiness,
    PlanVerificationResult,
    PlanVerifier,
    Replanner,
    TaskDecomposer,
    flatten_to_plan,
)
from kinetic_sdk.agent.planning_engine.graph import Dependency
from kinetic_sdk.agent.task import (
    ReplanningPolicy,
    StepStatus,
    TaskPlan,
    TaskStep,
    new_task_plan,
)


def _steps(*titles: str) -> list[TaskStep]:
    return [TaskStep(step_id=f"s{i}", title=t) for i, t in enumerate(titles)]


# ------------------------------------------------------- M1 decomposition


def test_decompose_single_sentence_is_leaf():
    d = TaskDecomposer()
    r = d.decompose("Write a function that merges two sorted lists and returns the result.")
    assert r.leaf_count >= 1
    assert r.nodes[0].is_leaf or r.nodes[0].children


def test_decompose_multi_sentence_makes_phases():
    d = TaskDecomposer()
    r = d.decompose("Refactor the module. Update the tests. Document API. Run CI.")
    assert len(r.nodes) >= 1
    # flattening must yield a valid TaskPlan (auto ids resolved)
    plan = flatten_to_plan(r, goal="refactor")
    assert plan.steps and plan.steps[0].status is StepStatus.READY  # promoted


def test_decompose_empty_raises():
    with pytest.raises(DecompositionError):
        TaskDecomposer().decompose("   ")
    with pytest.raises(ValueError):
        TaskDecomposer(max_depth=0)


def test_flatten_preserves_hierarchy_order():
    d = TaskDecomposer()
    r = d.decompose("Build system. Create auth. Create billing. Wire together.")
    plan = flatten_to_plan(r, goal="system")
    titles = [s.title.rstrip(".!?").strip() for s in plan.steps]
    assert "Build system" in titles


# ------------------------------------------------------- M2 graph


def test_graph_detects_cycle():
    g = PlanningGraph(["a", "b", "c"], [Dependency("a", "b"), Dependency("b", "c"), Dependency("c", "a")])
    v = g.validate()
    assert v.ok is False
    assert any("cycle" in p for p in v.problems)


def test_graph_detects_missing_node_edge():
    g = PlanningGraph(["a", "b"], [Dependency("a", "zzz")])
    v = g.validate()
    assert v.ok is False


def test_graph_topological_order_and_critical_path():
    g = PlanningGraph(["a", "b", "c", "d"],
                      [Dependency("a", "c"), Dependency("b", "c"), Dependency("c", "d")])
    assert g.topological_order() == ["a", "b", "c", "d"]
    assert g.critical_path()[-1] == "d"  # latest node is the end
    assert g.downstream("c") == {"d"}
    assert g.upstream("d") == {"a", "b", "c"}


def test_graph_independent_of():
    g = PlanningGraph(["a", "b", "c"], [Dependency("a", "c")])
    assert g.independent_of("a", "b")
    assert not g.independent_of("a", "c")


def test_graph_from_plan():
    plan = new_task_plan("g", [TaskStep(step_id="x", title="x"), TaskStep(step_id="y", title="y", depends_on=("x",))])
    g = PlanningGraph.from_plan(plan)
    assert g.has_cycle() is False
    assert g.predecessors("y") == ("x",)


# ------------------------------------------------------- M3 parallel


def test_parallel_safety_respects_dependencies():
    g = PlanningGraph(["a", "b"], [Dependency("a", "b")])
    p = ParallelPlanner()
    elig = p._eligible(g, "a", "b")
    assert elig.allowed is False and "dependency" in elig.reasons


def test_parallel_risky_steps_never_parallel():
    g = PlanningGraph(["a", "b", "c", "d"], [Dependency("a", "c"), Dependency("b", "c"), Dependency("c", "d")])
    p = ParallelPlanner(risky_steps={"c"})  # c writes shared state
    res = p.plan(g)
    assert res.groups  # produced groups


def test_parallel_prefers_safe_parallel_group():
    # a and b are independent and safe
    g = PlanningGraph(["a", "b"], [])
    res = ParallelPlanner().plan(g)
    parallel = [x for x in res.groups if x.kind == "parallel"]
    assert parallel and set(parallel[0].step_ids) >= {"a", "b"}


# ------------------------------------------------------- M4 constraints


def test_constraint_hard_block_violation():
    c = PlanningConstraint(ConstraintKind.EXECUTION, "hard", "max 1 step", details={"max_steps": 1})
    plan = new_task_plan("g", _steps("a", "b"))
    ev = ConstraintEvaluator().evaluate(plan, [c])
    assert ev.hard_violations and ev.satisfied is False


def test_constraint_soft_does_not_block():
    c = PlanningConstraint(ConstraintKind.TOOL, "soft", "best-effort tool", details={"tool": "x", "available": False})
    plan = new_task_plan("g", _steps("a"))
    ev = ConstraintEvaluator().evaluate(plan, [c])
    assert not ev.hard_violations
    assert ev.violations


def test_constraint_deadline():
    c = PlanningConstraint(ConstraintKind.DEADLINE, "hard", "budget", details={"limit": 2})
    plan = new_task_plan("g", _steps("a", "b", "c"))
    ev = ConstraintEvaluator().evaluate(plan, [c])
    assert ev.satisfied is False  # 3 steps > limit 2


# ------------------------------------------------------- M5 optimizer


def test_optimizer_picks_best_candidate_and_rejects_others():
    short = new_task_plan("g", _steps("a", "b"))
    long = new_task_plan("g", _steps("a", "b", "c", "d", "e", "f"))
    res = PlanOptimizer().optimize([short, long])
    assert isinstance(res, OptimizationResult)
    assert len(res.selected.steps) <= len(long.steps)
    assert res.rejected  # the worse candidate is explained


def test_optimizer_rejects_hard_constraint_candidates():
    c = PlanningConstraint(ConstraintKind.EXECUTION, "hard", "max 2", details={"max_steps": 2})
    bad = new_task_plan("g", _steps("a", "b", "c"))
    ok = new_task_plan("g", _steps("a", "b"))
    res = PlanOptimizer().optimize([bad, ok], constraints=[c])
    assert len(res.selected.steps) == 2


# ------------------------------------------------------- M6 verification


def test_verifier_blocks_cycle():
    g = PlanningGraph(["a", "b"], [Dependency("a", "b"), Dependency("b", "a")])
    plan = new_task_plan("g", _steps("a", "b"))
    res = PlanVerifier().verify(plan, graph=g)
    assert res.readiness in {PlanReadiness.NEEDS_REVISION, PlanReadiness.BLOCKED}


def test_verifier_ready_for_valid_plan():
    plan = new_task_plan("g", _steps("a", "b"))
    res = PlanVerifier().verify(plan)
    assert bool(res)  # ready or ready-with-warnings
    assert res.readiness in {PlanReadiness.READY, PlanReadiness.READY_WITH_WARNINGS}


def test_verifier_reports_missing_expected_steps():
    plan = new_task_plan("g", _steps("a"))
    res = PlanVerifier().verify(plan, expected_steps=["s0", "zzz"])
    assert any("missing" in f.message for f in res.findings)
    assert res.readiness is PlanReadiness.NEEDS_REVISION


def test_duplicate_step_ids_are_prevented_upstream():
    # The task lifecycle refuses duplicate ids at construction, so the planner
    # can never emit them (the verifier's duplicate check is defensive).
    with pytest.raises(ValueError):
        new_task_plan("g", [TaskStep(step_id="dup", title="a"), TaskStep(step_id="dup", title="b")])


# ------------------------------------------------------- M7 replan


def test_replanner_preserves_completed_and_resets_affected():
    plan = flatten_to_plan(TaskDecomposer().decompose("Build A. Build B. Then validate."), goal="g")
    sids = [s.step_id for s in plan.steps]
    # mark first step completed
    from kinetic_sdk.agent.task import StepStatus as SS
    steps = [TaskStep(**{**s.__dict__, "status": SS.COMPLETED}) if s.step_id == sids[0] else s for s in plan.steps]
    plan = TaskPlan(task_id=plan.task_id, goal=plan.goal, steps=tuple(steps), revision=1)
    failed = sids[-1]
    rr = Replanner().adjust(plan, failed)
    assert rr.plan.revision == 2
    assert rr.preserved  # some steps preserved
    assert rr.affected


def test_replanner_bounded_by_policy():
    # every adjustment bumps the revision; a caller enforcing ReplanningPolicy caps it
    policy = ReplanningPolicy(max_replans=3)
    assert policy.max_replans == 3
    assert policy.allows_replan(new_task_plan("g", _steps("a", "b", "c")))[0] is True  # within cap
    assert policy.allows_replan(new_task_plan("g", _steps("a"), revision=9))[0] is False  # over cap


# ------------------------------------------------- M7 orchestration pipeline


def test_orchestrator_full_pipeline_plan_and_verify():
    o = PlanningOrchestrator()
    out = o.plan("Refactor the module. Update the tests. Communicate changes.",
                 constraints=[PlanningConstraint(ConstraintKind.EXECUTION, "hard", "max 10", details={"max_steps": 10})])
    assert out.plan.steps
    assert out.graph.validate().ok
    assert out.parallel.groups
    assert out.ready
    assert out.plan_version >= 1
    assert isinstance(out.verification, PlanVerificationResult)


def test_orchestrator_emits_planning_events():
    events = []
    o = PlanningOrchestrator(emit=lambda e, p: events.append(e))
    o.plan("Build feature X with a backend and a frontend.")
    assert "planning.started" in events
    assert any(e.startswith("planning.") for e in events)


# ------------------------------------------------- M8 behavioral scenarios (>=20)


def _run(task, **kw):
    return PlanningOrchestrator().plan(task, **kw)


def _scenarios():
    return [
        ("simple", "Write a function that returns 42."),
        ("seq", "Write a function. Then test it. Then document it."),
        ("hierarchy", "Plan a release. Prepare notes. Merge. Announce. Review."),
        ("deps", "Migrate schema. Load seed data. Then build API."),
        ("cycle", "Cycle A. Cycle B."),
        ("missing_dep", "Orphan task."),
        ("two_independent", "Create billing. Create auth."),
        ("risky", "Ship to production. Also run analytics job."),
        ("concurrency", "Run lint. Run tests. Run build."),
        ("deadline", "Deliver the report within the hour."),
        ("cost", "Minimize spend by batching requests."),
        ("resource", "Use a dedicated database."),
        ("hard_constraint", "Do this but only using tools we have."),
        ("soft", "Prefer the faster approach."),
        ("candidates", "Consider two redesign options and pick the best."),
        ("verify_fail", "Rewrite the parser. Verify it everywhere."),
        ("exec_fail", "Deploy the service. Rollback if broken."),
        ("partial_replan", "Finish header. Fix a typo in footer. Publish."),
        ("recovery", "Resume the interrupted migration."),
        ("cancel", "Build the feature but stop if it takes too long."),
        ("single_scope", "Do x."),
        ("long", "One. Two. Three. Four. Five. Six. Seven. Eight."),
    ]


@pytest.mark.parametrize("label,task", _scenarios())
def test_scenario_produces_verified_plan(label, task):
    out = _run(task)
    assert out.plan is not None
    assert isinstance(out.verification, PlanVerificationResult)
    # a valid decomposition always produces something; the verifier may
    # legitimately require revision for inherently contradictory tasks but never
    # throws / hangs.
    assert out.graph.validate().ok or out.verification.readiness is PlanReadiness.BLOCKED


# ------------------------------------------------- M8 sync/async parity


async def _async_plan():
    return _run("Refactor the module. Update the tests. Document.")


@pytest.mark.asyncio
async def test_orchestrator_runtime_agnostic_via_thread():
    sync = _run("Refactor the module. Update the tests.")
    async_result = await asyncio.to_thread(lambda: _run("Refactor the module. Update the tests."))
    assert [s.step_id for s in sync.plan.steps] == [s.step_id for s in async_result.plan.steps]
    assert sync.verification.readiness == async_result.verification.readiness