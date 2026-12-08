"""Engine test boundary for ``kinetic_sdk.agent.execution`` (Phase 2 pilot).

``execution.py`` holds the execution-policy decision logic shared by the sync
``Agent`` and ``AsyncAgent`` loops. These tests pin the decisions directly
(timeout / retry resolution, circuit breaker, parallel thread-safety gate)
without driving a full agent loop — the loop-level behaviour is covered by
``test_tool_execution_policies.py`` and ``test_tool_recovery.py``.
"""

from __future__ import annotations

import pytest

from kinetic_sdk.agent.execution import (
    circuit_is_open,
    enforce_parallel_thread_safety,
    record_circuit_result,
    resolve_max_transient_retries,
    resolve_tool_timeout,
)
from kinetic_sdk.tool.base import ToolExecutionPolicy, ToolResult


class StubTool:
    """Minimal Tool surface the execution helpers actually touch."""

    def __init__(self, name="tool", *, thread_safe=False, execution_policy=None):
        self.name = name
        self.thread_safe = thread_safe
        self.execution_policy = execution_policy


def test_resolve_tool_timeout_policy_overrides_default():
    tool = StubTool(execution_policy=ToolExecutionPolicy(timeout_seconds=5.0))
    assert resolve_tool_timeout(tool.execution_policy, 120.0) == 5.0


def test_resolve_tool_timeout_falls_back_to_agent_default():
    assert resolve_tool_timeout(None, 120.0) == 120.0
    tool = StubTool(execution_policy=ToolExecutionPolicy(timeout_seconds=None))
    assert resolve_tool_timeout(tool.execution_policy, 120.0) == 120.0


def test_resolve_max_transient_retries():
    tool = StubTool(execution_policy=ToolExecutionPolicy(max_transient_retries=1))
    assert resolve_max_transient_retries(tool.execution_policy, 2) == 1
    assert resolve_max_transient_retries(None, 2) == 2
    tool_default = StubTool(execution_policy=ToolExecutionPolicy(max_transient_retries=None))
    assert resolve_max_transient_retries(tool_default.execution_policy, 2) == 2


def test_circuit_never_opens_without_policy():
    breakers: dict = {}
    assert circuit_is_open(None, breakers, "x", now=0.0) is False
    record_circuit_result(None, breakers, "x", ToolResult(error="boom"), now=0.0)
    assert circuit_is_open(None, breakers, "x", now=0.0) is False


def test_circuit_opens_after_threshold_failures():
    policy = ToolExecutionPolicy(circuit_breaker_threshold=2, circuit_breaker_cooldown_seconds=30.0)
    breakers: dict = {}
    record_circuit_result(policy, breakers, "x", ToolResult(error="e1"), now=100.0)
    assert circuit_is_open(policy, breakers, "x", now=100.0) is False
    record_circuit_result(policy, breakers, "x", ToolResult(error="e2"), now=100.0)
    assert circuit_is_open(policy, breakers, "x", now=100.0) is True


def test_circuit_success_resets_failures():
    policy = ToolExecutionPolicy(circuit_breaker_threshold=2, circuit_breaker_cooldown_seconds=30.0)
    breakers: dict = {}
    record_circuit_result(policy, breakers, "x", ToolResult(error="e1"), now=100.0)
    record_circuit_result(policy, breakers, "x", ToolResult(output="ok"), now=101.0)
    assert breakers["x"] == (0, None)
    record_circuit_result(policy, breakers, "x", ToolResult(error="e1"), now=102.0)
    assert circuit_is_open(policy, breakers, "x", now=102.0) is False


def test_circuit_expiry_resets_after_cooldown():
    policy = ToolExecutionPolicy(circuit_breaker_threshold=1, circuit_breaker_cooldown_seconds=30.0)
    breakers: dict = {}
    record_circuit_result(policy, breakers, "x", ToolResult(error="e1"), now=100.0)
    assert circuit_is_open(policy, breakers, "x", now=120.0) is True
    # Past the cooldown the query itself resets the breaker to a clean slate.
    assert circuit_is_open(policy, breakers, "x", now=131.0) is False
    assert breakers["x"] == (0, None)


def test_parallel_thread_safety_allows_thread_safe_tools():
    tools = [
        StubTool("a", thread_safe=True),
        StubTool("b", thread_safe=True),
    ]
    enforce_parallel_thread_safety(tools)  # must not warn or raise


def test_parallel_thread_safety_warns_for_unsafe_tool():
    with pytest.warns(RuntimeWarning, match="thread_safe=False"):
        enforce_parallel_thread_safety([StubTool("unsafe", thread_safe=False)])


def test_parallel_thread_safety_raises_when_enforced(monkeypatch):
    monkeypatch.setenv("KINETIC_ENFORCE_THREAD_SAFE", "error")
    with pytest.raises(RuntimeError, match="thread_safe=False"):
        enforce_parallel_thread_safety([StubTool("unsafe", thread_safe=False)])