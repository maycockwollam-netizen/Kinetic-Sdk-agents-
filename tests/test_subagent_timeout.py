"""Per-subagent wall-clock timeout + recursion-depth containment tests.

The timeout is the "timed_out" reservation that used to sit unused on
``SubagentStatus``. Running the child on its own thread also means a deep
delegate->delegate chain is bounded by the shared budget, not by Python's
interpreter recursion limit.
"""

from __future__ import annotations

import time

import pytest

from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.security.audit import InMemoryAuditLogger
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.subagent import (
    DelegateTool,
    SpawnBudget,
    SubagentSpec,
    SubagentStatus,
    SubagentTimeoutError,
    classify_subagent_error,
    run_subagent,
)
from kinetic_sdk.testing import MockLLMClient, text_response

from ._helpers import LoopLLM

SLOW_SPEC = SubagentSpec(
    name="slow",
    system_prompt="You take forever.",
    description="Never finishes quickly.",
    model="slow-model",
)


class _SlowLLM(MockLLMClient):
    """An LLM whose turn always blocks for a while before answering."""

    def __init__(self, delay: float = 0.2) -> None:
        super().__init__([])
        self._delay = delay

    def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        time.sleep(self._delay)
        return text_response("finally done")


def _parent() -> Agent:
    return Agent(llm=MockLLMClient([]), permission_policy=PermissivePolicy())


def test_run_subagent_timeout_raises_and_audits_timed_out() -> None:
    parent = _parent()
    with pytest.raises(SubagentTimeoutError, match="did not finish"):
        run_subagent(
            parent,
            SLOW_SPEC,
            "do it",
            SpawnBudget(100),
            llm_factory=lambda model: _SlowLLM(),
            timeout=0.02,
        )
    finishes = [
        e for e in parent.audit_logger.entries if e["event"] == "subagent_finished"
    ]
    assert [e["outcome"] for e in finishes] == ["timed_out"]


def test_run_subagent_completes_when_within_timeout() -> None:
    parent = _parent()
    result = run_subagent(
        parent,
        SubagentSpec(name="quick", system_prompt="p", description="d"),
        "task",
        SpawnBudget(100),
        timeout=5.0,
    )
    assert result.status is SubagentStatus.SUCCESS
    assert result.final_message == ""


def test_timeout_error_classifies_to_timed_out() -> None:
    assert classify_subagent_error(SubagentTimeoutError("boom")) is (
        SubagentStatus.TIMED_OUT
    )


def test_delegate_tool_maps_timeout_to_error_result() -> None:
    budget = SpawnBudget(100)
    delegate = DelegateTool(
        [SLOW_SPEC],
        budget=budget,
        llm_factory=lambda model: _SlowLLM(),
        timeout=0.02,
    )
    parent = Agent(
        llm=MockLLMClient([]),
        tools=[delegate],
        permission_policy=PermissivePolicy(),
    )
    delegate.bind(parent)

    result = delegate.execute(
        subagent_name="slow", task_prompt="please hurry"
    )
    assert result.is_error
    assert result.metadata["delegation_status"] == "timed_out"
    assert "timed_out" in result.error


LOOP_SPEC = SubagentSpec(
    name="loop",
    system_prompt="You must keep delegating the same task forever.",
    description="Runaway fixture: delegates without any stop condition.",
)


def test_deep_delegation_chain_is_bounded_by_budget_not_recursion() -> None:
    # A shared LoopLLM always answers with another delegate call, so the
    # nesting deepens until the budget gives out. Each level runs on its OWN
    # thread (run_subagent), so the chain can walk 120 levels deep — far
    # past the ~40 levels that would previously blow the interpreter stack —
    # and is stopped by the budget, not by RecursionError.
    budget = SpawnBudget(max_total_tool_calls=120)
    loop_llm = LoopLLM("delegate", {"subagent_name": "loop", "task_prompt": "again"})
    delegate = DelegateTool([LOOP_SPEC], budget=budget)
    audit = InMemoryAuditLogger()
    root = Agent(
        llm=loop_llm,
        tools=[delegate],
        permission_policy=PermissivePolicy(),
        audit_logger=audit,
        max_iterations=3,
    )
    delegate.bind(root)

    final = root.run("start the runaway")

    assert isinstance(final, str)
    assert budget.used == 120
    assert budget.exhausted
    spawns = [e for e in audit.entries if e["event"] == "subagent_spawn"]
    # The chain really walked deep: a genuinely nested delegation tree, not
    # a shallow set of siblings. Any depth >= 60 would previously have hit
    # the recursion limit.
    assert len(spawns) >= 60
    blocked = [
        e
        for e in audit.entries
        if e["event"] == "subagent_finished" and e["outcome"] == "budget_exceeded"
    ]
    assert blocked