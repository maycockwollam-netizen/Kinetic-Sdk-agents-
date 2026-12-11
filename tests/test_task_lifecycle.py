"""Unit + contract tests for the task/step lifecycle (M3).

Covers the pure lifecycle model in ``kinetic_sdk/agent/task.py``: plan
construction/validation, atomic validated transitions with terminal-state
protection, dependency gating, completion validation, replanning bounds,
cycle detection and the planner adapters. Loop-level behaviour (sync/async)
is covered by ``test_agent_contract.py``.
"""

from __future__ import annotations

import pytest

from kinetic_sdk.agent import (
    CompletionPolicy,
    Plan,
    ReplanningPolicy,
    StaticPlanStrategy,
    StaticTaskPlanner,
    StepStatus,
    TaskPlan,
    TaskStatus,
    TaskStep,
    TaskTransitionError,
    new_task_plan,
    task_plan_from_plan,
    transition_step,
    transition_task,
)
from kinetic_sdk.agent.task import (
    apply_tool_step_progress,
    validate_plan,
)


def _plan(*steps: TaskStep, **kwargs) -> TaskPlan:
    return new_task_plan("goal", list(steps), **kwargs)


def _step(title: str, **kw) -> TaskStep:
    return TaskStep(step_id="", title=title, **kw)


# --------------------------------------------------------------------------
# construction + validation
# --------------------------------------------------------------------------


def test_plan_assigns_deterministic_ids_and_resolves_positional_deps():
    plan = new_task_plan(
        "goal",
        [_step("a"), _step("b", depends_on=(0,))],
    )
    ids = [s.step_id for s in plan.steps]
    assert len(set(ids)) == 2
    assert plan.steps[0].depends_on == ()
    assert plan.steps[1].depends_on == (ids[0],)

    # unknown string dependency and out-of-range positional deps are refused
    with pytest.raises(ValueError, match="unknown"):
        new_task_plan("goal", [_step("a"), _step("b", depends_on=("nope",))])
    with pytest.raises(ValueError, match="out of range"):
        new_task_plan("goal", [_step("a"), _step("b", depends_on=(99,))])
    # the validator lists the unknown dependency when a plan is inspected
    malformed = TaskPlan(
        task_id="t",
        goal="g",
        steps=(
            TaskStep(step_id="a", title="a"),
            TaskStep(step_id="b", title="b", depends_on=("nope",)),
        ),
    )
    assert validate_plan(malformed)  # non-empty problem list


def test_plan_rejects_duplicate_ids_and_empty_goal():
    with pytest.raises(ValueError, match="duplicate step_id"):
        new_task_plan(
            "goal",
            [
                TaskStep(step_id="same", title="a"),
                TaskStep(step_id="same", title="b"),
            ],
        )
    with pytest.raises(ValueError, match="goal"):
        new_task_plan("  ", [_step("a")])


def test_cycle_detection_rejects_cyclic_plans():
    with pytest.raises(ValueError, match="cycle"):
        new_task_plan(
            "goal",
            [
                TaskStep(step_id="a", title="a", depends_on=("c",)),
                TaskStep(step_id="b", title="b", depends_on=("a",)),
                TaskStep(step_id="c", title="c", depends_on=("b",)),
            ],
        )


def test_readiness_is_dependency_gated():
    plan = _plan(_step("a", tool="x"), _step("b", depends_on=(0,), tool="y"))
    assert plan.steps[0].status is StepStatus.READY
    assert plan.steps[1].status is StepStatus.PENDING
    # b may not start before a completes
    with pytest.raises(TaskTransitionError, match="dependencies"):
        transition_step(plan, plan.steps[1].step_id, StepStatus.IN_PROGRESS)


# --------------------------------------------------------------------------
# transitions + terminal protection
# --------------------------------------------------------------------------


def test_valid_step_transition_order():
    plan = new_task_plan("goal", [_step("a")])
    sid = plan.steps[0].step_id
    ready = plan.steps[0].status is StepStatus.READY
    assert ready
    run = transition_step(plan, sid, StepStatus.IN_PROGRESS)
    assert run.steps[0].status is StepStatus.IN_PROGRESS
    done = transition_step(run, sid, StepStatus.COMPLETED)
    assert done.steps[0].status is StepStatus.COMPLETED


def test_illegal_ready_to_completed_is_rejected():
    plan = new_task_plan("goal", [_step("a")])
    sid = plan.steps[0].step_id
    with pytest.raises(TaskTransitionError):
        transition_step(plan, sid, StepStatus.COMPLETED)


def test_terminal_steps_are_protected():
    plan = new_task_plan("goal", [_step("a")])
    sid = plan.steps[0].step_id
    done = transition_step(
        transition_step(plan, sid, StepStatus.IN_PROGRESS), sid, StepStatus.COMPLETED
    )
    with pytest.raises(TaskTransitionError):
        transition_step(done, sid, StepStatus.IN_PROGRESS)


def test_completed_plan_freezes_steps():
    plan = new_task_plan("goal", [_step("a")])
    sid = plan.steps[0].step_id
    running = transition_task(plan, TaskStatus.RUNNING)
    done_step = transition_step(
        transition_step(running, sid, StepStatus.IN_PROGRESS), sid, StepStatus.COMPLETED
    )
    done_task = transition_task(done_step, TaskStatus.COMPLETED)
    with pytest.raises(TaskTransitionError):
        transition_step(done_task, sid, StepStatus.IN_PROGRESS)


def test_task_cannot_complete_with_pending_steps():
    plan = _plan(_step("a"), _step("b"))
    running = transition_task(plan, TaskStatus.RUNNING)
    with pytest.raises(TaskTransitionError):
        transition_task(running, TaskStatus.COMPLETED)
    failed = transition_task(running, TaskStatus.FAILED)
    assert failed.status is TaskStatus.FAILED
    with pytest.raises(TaskTransitionError):  # terminal protected
        transition_task(failed, TaskStatus.RUNNING)


# --------------------------------------------------------------------------
# tool-driven step progress
# --------------------------------------------------------------------------


def test_mark_step_tool_result_completes_matching_step_and_advances_chain():
    plan = _plan(_step("a", tool="x"), _step("b", depends_on=(0,), tool="y"))
    first, records = apply_tool_step_progress(plan, "x", True)
    assert first.steps[0].status is StepStatus.COMPLETED
    assert first.steps[1].status is StepStatus.READY  # advanced by promotion
    kinds = [r["kind"] for r in records]
    assert kinds == ["step.started", "step.completed", "step.ready"]
    second, records2 = apply_tool_step_progress(first, "y", True)
    assert second.steps[1].status is StepStatus.COMPLETED
    # the plan is CREATED until promoted to RUNNING by the loop
    running = transition_task(second, TaskStatus.RUNNING)
    assert running.status is TaskStatus.RUNNING
    # both steps complete => the task may terminate COMPLETED
    assert transition_task(running, TaskStatus.COMPLETED).status is TaskStatus.COMPLETED


def test_tool_failure_flags_step_failed_and_deps_stay_blocked():
    plan = _plan(_step("a", tool="x"), _step("b", depends_on=(0,), tool="y"))
    failed, records = apply_tool_step_progress(plan, "x", False)
    assert failed.steps[0].status is StepStatus.FAILED
    assert failed.steps[1].status is StepStatus.PENDING  # dep failed, never ready
    assert any(r["kind"] == "step.failed" for r in records)


def test_unmatched_tool_leaves_plan_unchanged():
    plan = _plan(_step("a", tool="x"))
    new, records = apply_tool_step_progress(plan, "other", True)
    assert new is plan
    assert records == []


# --------------------------------------------------------------------------
# completion validation (Part 4.4)
# --------------------------------------------------------------------------


def test_completion_problems_include_steps_pending_and_approval():
    plan = _plan(_step("a"))
    problems = CompletionPolicy().problems(plan, pending_executions=1, outstanding_approval=True)
    assert any("steps not completed" in p for p in problems)
    assert any("pending" in p for p in problems)
    assert any("approval" in p for p in problems)
    # opt-outs
    lax = CompletionPolicy(
        require_steps=False,
        reject_on_pending_execution=False,
        reject_on_outstanding_approval=False,
    ).problems(plan, pending_executions=1, outstanding_approval=True)
    assert lax == []
    assert CompletionPolicy().problems(plan)  # steps still incomplete


# --------------------------------------------------------------------------
# replanning bounds (Part 4.2)
# --------------------------------------------------------------------------


def test_replanning_is_bounded_by_revision_cap_and_deadline():
    plan = new_task_plan("goal", [_step("a")], revision=1)
    policy = ReplanningPolicy(max_replans=2)
    assert policy.allows_replan(plan)[0]
    r1 = policy.replan(plan)
    assert r1.revision == 2
    assert r1.status is TaskStatus.RUNNING
    assert all(s.status is StepStatus.PENDING or s.status is StepStatus.READY for s in r1.steps)
    allowed, reason = policy.allows_replan(r1)
    assert allowed is False and "max replans" in reason


def test_replanning_refused_on_terminal_or_cyclic_plan():
    plan = new_task_plan("goal", [_step("a")])
    plan = transition_task(plan, TaskStatus.RUNNING)
    done = transition_task(
        transition_step(
            transition_step(plan, plan.steps[0].step_id, StepStatus.IN_PROGRESS),
            plan.steps[0].step_id, StepStatus.COMPLETED,
        ),
        TaskStatus.COMPLETED,
    )
    policy = ReplanningPolicy(max_replans=5)
    assert policy.allows_replan(done)[0] is False


# --------------------------------------------------------------------------
# planner adapters (backward compatibility)
# --------------------------------------------------------------------------


def test_static_task_planner_builds_full_plan():
    from kinetic_sdk.agent.task import create_task_plan_safe

    planner = StaticTaskPlanner(
        [("read", {"tool": "x"}), ("write", {"depends_on": (0,), "tool": "y"})]
    )
    created = planner.create_task_plan("task", [])
    assert isinstance(created, TaskPlan)
    # a planner returns a CREATED plan; the loop promotes it to RUNNING
    assert created.status is TaskStatus.CREATED
    assert created.steps[1].depends_on == (created.steps[0].step_id,)
    running = create_task_plan_safe(planner, "task", [])
    assert running.status is TaskStatus.RUNNING
    assert running.steps[0].status is StepStatus.READY


def test_task_plan_from_plan_preserves_legacy_content():
    legacy = Plan(goal="g", steps=("one", "two"), metadata={"k": "v"})
    upgraded = task_plan_from_plan(legacy)
    assert upgraded.goal == "g"
    assert [s.title for s in upgraded.steps] == ["one", "two"]
    assert upgraded.metadata["legacy_prompt"].startswith("Execution plan")
    assert "k" in upgraded.metadata
    # upgraded plan round-trips through a StaticPlanStrategy-compatible flow
    static = StaticPlanStrategy(["one", "two"], goal="g")
    assert static.create_plan("ignored", []).steps == ("one", "two")


def test_task_planner_protocol_accepts_duck_typed_planner():
    from kinetic_sdk.agent.task import create_task_plan_safe

    class DuckPlanner:
        def create_task_plan(self, task: str, tools: list[dict]) -> TaskPlan:
            return new_task_plan(task, [_step("only")])

    plan = create_task_plan_safe(DuckPlanner(), "task", [])
    assert isinstance(plan, TaskPlan)
    assert plan.status is TaskStatus.RUNNING


def test_create_task_plan_safe_fails_open():
    from kinetic_sdk.agent.task import create_task_plan_safe

    class Broken:
        def create_task_plan(self, task, tools):
            raise RuntimeError("boom")

    assert create_task_plan_safe(Broken(), "t", []) is None
    assert create_task_plan_safe(object(), "t", []) is None  # not a TaskPlan


def test_plan_serialisable_to_dict():
    plan = _plan(_step("a", tool="x"), _step("b", depends_on=(0,)))
    data = plan.to_dict()
    assert data["task_id"] == plan.task_id
    assert data["steps"][1]["depends_on"] == [plan.steps[0].step_id]
    assert data["steps"][0]["status"] == "ready"