"""Tests for bounded parallel sub-agent orchestration."""

from __future__ import annotations

import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from kinetic_sdk.agent.agent import Agent, AnswerNotVerifiedError
from kinetic_sdk.agent.planning import VerificationResult
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.subagent import (
    FirstSuccessMerger,
    MajorityVoteMerger,
    SpawnBudget,
    SubagentPool,
    SubagentSpec,
    map_reduce_subagents,
    spawn_subagent_pool,
)
from kinetic_sdk.subagent.delegation import DelegationResult, SubagentStatus
from kinetic_sdk.subagent.pool import _SerializedLLMClient
from kinetic_sdk.testing import MockLLMClient, text_response


def _spec(name: str) -> SubagentSpec:
    return SubagentSpec(name=name, system_prompt="worker", description=f"task {name}")


def test_pool_limits_workers_and_preserves_spec_order(monkeypatch: pytest.MonkeyPatch) -> None:
    running = 0
    peak = 0
    lock = threading.Lock()

    def fake_run(parent, spec, task, budget, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal running, peak
        assert task == spec.description
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.03)
        with lock:
            running -= 1
        return DelegationResult(spec.name, spec.name + "-id")

    monkeypatch.setattr("kinetic_sdk.subagent.pool.run_subagent", fake_run)
    parent = Agent(llm=MockLLMClient([]), permission_policy=PermissivePolicy())
    results = SubagentPool(2).run_all(parent, [_spec("one"), _spec("two"), _spec("three")], SpawnBudget())
    assert [result.final_message for result in results] == ["one", "two", "three"]
    assert peak == 2


def test_pool_rejects_invalid_concurrency() -> None:
    with pytest.raises(ValueError, match="positive"):
        SubagentPool(0)


def test_spawn_pool_default_merge_and_existing_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_all(self, parent, specs, budget, **kwargs):  # type: ignore[no-untyped-def]
        return [DelegationResult("first", "a"), DelegationResult("second", "b")]

    monkeypatch.setattr(SubagentPool, "run_all", fake_run_all)
    parent = Agent(llm=MockLLMClient([]), permission_policy=PermissivePolicy())
    assert spawn_subagent_pool(parent, [_spec("one"), _spec("two")]) == (
        "first\n\n--- Sub-agent result ---\n\nsecond"
    )


def test_spawn_pool_raises_existing_verification_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        SubagentPool,
        "run_all",
        lambda self, parent, specs, budget, **kwargs: [DelegationResult("wrong", "a")],
    )
    class RejectingVerifier:
        def verify(self, task, answer, plan):  # type: ignore[no-untyped-def]
            return VerificationResult(False, "missing proof")

    parent = Agent(
        llm=MockLLMClient([]),
        permission_policy=PermissivePolicy(),
        answer_verifier=RejectingVerifier(),
    )
    with pytest.raises(AnswerNotVerifiedError, match="rejected"):
        spawn_subagent_pool(parent, [_spec("one")])


class _RaceDetectingMockLLMClient(MockLLMClient):
    """A MockLLMClient that makes overlapping calls observable in tests."""

    def __init__(self, responses):  # type: ignore[no-untyped-def]
        super().__init__(responses)
        self._active = 0
        self._active_lock = threading.Lock()
        self.overlapped = False

    def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[no-untyped-def]
        with self._active_lock:
            self._active += 1
            self.overlapped = self.overlapped or self._active > 1
        try:
            # Give every pool worker a chance to enter an unprotected client.
            time.sleep(0.002)
            return super().chat(messages, tools=tools, system=system, **kwargs)
        finally:
            with self._active_lock:
                self._active -= 1


def _reply_for_task(messages, tools, system):  # type: ignore[no-untyped-def]
    del tools, system
    return text_response(f"reply-for-{messages[-1]['content']}")


def test_pool_serializes_shared_mock_llm_calls_across_repeated_runs() -> None:
    specs = [_spec(f"worker-{index}") for index in range(8)]
    expected = [f"reply-for-task worker-{index}" for index in range(8)]

    # A separate run repeatedly exercises actual thread contention. Each
    # response callable is input-sensitive, so a worker receiving another
    # worker's turn cannot accidentally satisfy the assertion.
    for _ in range(10):
        shared_llm = _RaceDetectingMockLLMClient([_reply_for_task] * len(specs))
        parent = Agent(llm=shared_llm, permission_policy=PermissivePolicy())
        results = SubagentPool(max_concurrency=len(specs)).run_all(
            parent, specs, SpawnBudget(max_total_tool_calls=1000)
        )
        assert [result.final_message for result in results] == expected
        assert not shared_llm.overlapped


def test_serialized_llm_client_serializes_chat_without_changing_response() -> None:
    inner = _RaceDetectingMockLLMClient([text_response("one"), text_response("two")])
    client = _SerializedLLMClient(inner)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(client.chat, [{"role": "user", "content": str(index)}])
            for index in range(2)
        ]
        responses = [future.result() for future in futures]

    assert sorted(response.content for response in responses) == ["one", "two"]
    assert not inner.overlapped


def test_pool_forwards_factory_and_builds_client_per_inherited_model() -> None:
    parent = Agent(llm=MockLLMClient([]), permission_policy=PermissivePolicy())
    specs = [_spec("one"), _spec("two")]
    built_models: list[str] = []

    def factory(model: str) -> MockLLMClient:
        built_models.append(model)
        return MockLLMClient([text_response(f"done-{len(built_models)}")], model=model)

    results = SubagentPool(max_concurrency=2).run_all(
        parent, specs, SpawnBudget(), llm_factory=factory
    )

    assert built_models == [parent.llm.model, parent.llm.model]
    assert sorted(result.final_message for result in results) == ["done-1", "done-2"]


def test_spawn_pool_forwards_llm_factory() -> None:
    parent = Agent(llm=MockLLMClient([]), permission_policy=PermissivePolicy())
    built_models: list[str] = []

    def factory(model: str) -> MockLLMClient:
        built_models.append(model)
        return MockLLMClient([text_response("done")], model=model)

    assert spawn_subagent_pool(parent, [_spec("one")], llm_factory=factory) == "done"
    assert built_models == [parent.llm.model]


def test_unwrap_guarded_client_through_serialized_wrapper() -> None:
    from kinetic_sdk.subagent.budget import RepetitionCircuitBreaker, SpawnBudget
    from kinetic_sdk.subagent.delegation import _GuardedLLMClient, unwrap_guarded_client

    base = MockLLMClient([])
    guarded = _GuardedLLMClient(
        base, budget=SpawnBudget(100), breaker=RepetitionCircuitBreaker(3), agent_id="a"
    )
    serialized = _SerializedLLMClient(guarded)  # pool wraps a guarded parent client
    assert unwrap_guarded_client(serialized) is base
    assert unwrap_guarded_client(guarded) is base
    assert unwrap_guarded_client(base) is base  # plain client unchanged


def test_pool_warns_when_sharing_non_thread_safe_tools() -> None:
    from kinetic_sdk.tool import Tool, ToolResult

    class MutableTool(Tool):
        name = "mutable"
        description = "Mutates nothing here but is not declared thread-safe."
        parameters: dict[str, Any] = {"type": "object"}

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(output="ok")

    parent = Agent(
        llm=MockLLMClient([text_response("ok")]),
        tools=[MutableTool()],
        permission_policy=PermissivePolicy(),
    )
    with pytest.warns(RuntimeWarning, match="thread_safe=False"):
        results = SubagentPool(2).run_all(parent, [_spec("w")], SpawnBudget(50))
    # The warning is non-fatal by default; the worker still completes.
    assert results[0] is not None


def test_pool_isolate_tools_rejects_non_shareable_tool() -> None:
    from kinetic_sdk.tool import Tool, ToolResult

    class MutableTool(Tool):
        name = "mutable"
        description = "Mutable state; neither thread_safe nor cloneable."
        parameters: dict[str, Any] = {"type": "object"}

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(output="ok")

    parent = Agent(
        llm=MockLLMClient([text_response("ok")]),
        tools=[MutableTool()],
        permission_policy=PermissivePolicy(),
    )
    results = SubagentPool(2).run_all(
        parent, [_spec("w")], SpawnBudget(50), isolate_tools=True
    )
    # Spawn raises SubagentError; the pool isolates it as a failed worker.
    assert results == [None]


def test_pool_shared_tool_gate_honors_strict_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kinetic_sdk.tool import Tool, ToolResult

    class MutableTool(Tool):
        name = "mutable"
        description = "Mutable state."
        parameters: dict[str, Any] = {"type": "object"}

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(output="ok")

    monkeypatch.setenv("KINETIC_ENFORCE_THREAD_SAFE", "error")
    parent = Agent(
        llm=MockLLMClient([text_response("ok")]),
        tools=[MutableTool()],
        permission_policy=PermissivePolicy(),
    )
    with pytest.raises(RuntimeError, match="thread_safe=False"):
        SubagentPool(2).run_all(parent, [_spec("w")], SpawnBudget(50))


def test_pool_shares_thread_safe_tools_without_warning() -> None:
    from kinetic_sdk.testing import MockTool

    parent = Agent(
        llm=MockLLMClient([text_response("ok")]),
        tools=[MockTool(name="safe", result="x")],
        permission_policy=PermissivePolicy(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning now fails the test
        results = SubagentPool(2).run_all(parent, [_spec("w")], SpawnBudget(50))
    assert results[0] is not None


def test_map_reduce_runs_items_and_joins() -> None:
    def handler(messages, tools, system):  # type: ignore[no-untyped-def]
        last = next(
            m["content"]
            for m in reversed(messages)
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        )
        return text_response(f"processed {last}")

    parent = Agent(
        llm=MockLLMClient([handler] * 10),
        permission_policy=PermissivePolicy(),
    )
    outcome = map_reduce_subagents(parent, _spec("worker"), ["a", "b", "c"], max_concurrency=1)
    assert [r.final_message for r in outcome.results] == ["processed a", "processed b", "processed c"]
    assert len(outcome) == 3
    assert "processed a" in outcome.merged and "processed c" in outcome.merged


def test_map_reduce_preserves_order_and_isolates_failures(monkeypatch) -> None:
    calls: list[int] = []

    def fake_run(parent, spec, task, budget, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(int(task))
        if task == "1":
            raise RuntimeError("boom")
        return DelegationResult(f"ok {task}", "id")

    monkeypatch.setattr("kinetic_sdk.subagent.pool.run_subagent", fake_run)
    parent = Agent(llm=MockLLMClient([]), permission_policy=PermissivePolicy())
    outcome = map_reduce_subagents(parent, _spec("w"), ["0", "1", "2"], max_concurrency=1)
    assert [r is None for r in outcome.results] == [False, True, False]
    assert calls == [0, 1, 2]


def test_first_success_merger() -> None:
    results = [
        DelegationResult("bad", "a1", status=SubagentStatus.NEEDS_MORE_INFO),
        DelegationResult("good", "a2", status=SubagentStatus.SUCCESS),
        DelegationResult("good2", "a3", status=SubagentStatus.SUCCESS),
    ]
    assert FirstSuccessMerger().merge(results) == "good"
    assert FirstSuccessMerger().merge([None, None]) == ""


def test_majority_vote_merger() -> None:
    results = [
        DelegationResult("m1", "a1", status=SubagentStatus.SUCCESS, data={"choice": "x"}),
        DelegationResult("m2", "a2", status=SubagentStatus.SUCCESS, data={"choice": "y"}),
        DelegationResult("m3", "a3", status=SubagentStatus.SUCCESS, data={"choice": "x"}),
    ]
    assert MajorityVoteMerger().merge(results) == "x (2 votes)"
    # tie -> earliest value wins
    tie = [
        DelegationResult("m", "a1", data={"choice": "y"}),
        DelegationResult("m", "a2", data={"choice": "x"}),
    ]
    assert MajorityVoteMerger().merge(tie).startswith("y")
