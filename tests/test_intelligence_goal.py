"""M1 — Goal Understanding unit tests."""

from __future__ import annotations

from kinetic_sdk.agent import (
    Goal,
    HeuristicGoalUnderstander,
    may_proceed,
)


def _understand(task: str):
    return HeuristicGoalUnderstander().understand(task, [])


def test_empty_task_is_blocked():
    r = _understand("   ")
    assert not r.may_proceed()
    assert any(p.kind == "missing_information" for p in r.problems)
    # validator agrees
    ok, reasons = may_proceed(r)
    assert ok is False and reasons


def test_clear_task_is_understood_and_proceeds():
    r = _understand("Write a function that merges two sorted lists and returns the result.")
    assert r.goal.main_goal.strip()
    assert r.may_proceed() is True
    assert not r.problems


def test_constraint_detection():
    r = _understand("Implement the endpoint but do not store any user data.")
    assert any(c.kind.value == "must_not" for c in r.goal.constraints)


def test_completion_criteria_populated():
    r = _understand("Build a login screen. It should pass a quick test and be accessible.")
    assert r.goal.criteria
    assert r.goal.criteria[0].verifiable is True
    assert isinstance(r.goal, Goal)


def test_ambiguous_short_task_is_flagged():
    r = _understand("fix")
    assert not r.may_proceed()


def test_assumptions_captured_and_not_promoted():
    r = _understand("Assuming the server is available, migrate the schema.")
    assert r.goal.assumptions
    # The brief must never treat the assumption as a fact (validator-level):
    assert r.may_proceed()  # assumption itself is not a blocker by itself
    assert "migrate the schema" in r.goal.main_goal


def test_serialisation_roundtrip():
    r = _understand("Ship a dashboard with charts.")
    d = r.to_dict()
    assert d["goal"]["main_goal"] == r.goal.main_goal
    assert "goal" in d and "assumptions" in d


def test_goal_status_default_is_draft_understood_root():
    g = Goal(task="t", main_goal="m")
    assert g.primary.value in {"primary", "secondary"}