"""Executable semantic parity contract for sync and async agent loops."""

from __future__ import annotations

from typing import Any

import pytest

from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.agent.async_classifier import AsyncTaskClassifier
from kinetic_sdk.agent.budget import RunBudget
from kinetic_sdk.agent.classifier import Classification, TaskClassifier, TaskComplexity
from kinetic_sdk.agent.modes import AgentMode
from kinetic_sdk.context.manager import SimpleTruncateContextManager
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import AllowListPolicy, PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool
from kinetic_sdk.tool.base import ToolResult

pytestmark = pytest.mark.asyncio


def _call(name: str, arguments: dict[str, Any], call_id: str = "call") -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)])


def _normalise(agent: Agent | AsyncAgent, events: list[str], calls: list[dict[str, Any]], results: list[ToolResult], final: str) -> dict[str, Any]:
    """Keep only public, deterministic observables shared by both loops."""
    return {
        "final": final,
        "events": events,
        "tool_calls": calls,
        "tool_results": [
            {"output": result.output, "error": result.error, "metadata": result.metadata,
             "failure_category": result.failure_category, "artifacts": result.artifacts}
            for result in results
        ],
        "messages": agent.state.messages,
        "usage": agent.usage.snapshot().to_dict(),
    }


class _FlashClassifier(TaskClassifier):
    def classify(self, task: str) -> Classification:
        return Classification(TaskComplexity.SIMPLE, AgentMode.FLASH, 1.0)


class _AsyncFlashClassifier(AsyncTaskClassifier):
    async def classify(self, task: str) -> Classification:
        return Classification(TaskComplexity.SIMPLE, AgentMode.FLASH, 1.0)


def _scenario(name: str) -> tuple[list[LLMResponse], dict[str, Any], ToolResult | str]:
    if name == "text":
        return [text_response("done")], {}, "ok"
    if name == "one_tool":
        return [_call("work", {"n": 1}), text_response("done")], {}, "ok"
    if name == "many_tools":
        return [
            LLMResponse(tool_calls=[
                ToolCall(id="a", name="work", arguments={"n": 1}),
                ToolCall(id="b", name="work", arguments={"n": 2}),
            ]),
            text_response("done"),
        ], {}, "ok"
    if name == "tool_error":
        return [_call("work", {}), text_response("recovered")], {}, ToolResult(error="boom")
    if name == "permission_denied":
        return [_call("work", {}), text_response("denied")], {"permission_policy": AllowListPolicy()}, "ok"
    if name == "run_budget":
        return [_call("work", {}), text_response("unreachable")], {"run_budget": RunBudget(max_llm_calls=1)}, "ok"
    if name == "max_iterations":
        return [_call("work", {}), _call("work", {})], {"max_iterations": 1}, "ok"
    if name == "structured_success":
        return [text_response('{"answer": "yes"}')], {"output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}, "ok"
    if name == "structured_failure":
        return [text_response("not json"), text_response("still not json"), text_response("no")], {"output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}, "structured_retries": 2}, "ok"
    if name == "context_compaction":
        return [_call("work", {"n": 1}), _call("work", {"n": 2}), text_response("done")], {"context_manager": SimpleTruncateContextManager(keep_last_tool_results=1, safety_threshold=0.01), "model_context_limit": 1}, "x" * 200
    if name == "flash_escalation":
        return [_call("work", {}), text_response("escalated")], {"classifier": _FlashClassifier()}, ToolResult(error="boom")
    if name == "verification_unverified":
        # First answer matches the verification schema structurally but has no
        # proof -> verification_unverified + correction retry; second answer
        # carries proof -> verified.
        return [
            text_response('{"changed_files": [], "commands_run": [], "test_results": {}}'),
            text_response('{"changed_files": ["a.py"], "commands_run": ["pytest"], "test_results": {"all": "passed"}}'),
        ], {"verify": True}, "ok"
    if name == "tool_error_guidance":
        # Two consecutive tool errors trip the guidance threshold (2), both
        # loops must emit `agent.tool_error_guidance` and inject the same
        # strategy-change user message before recovering.
        return [
            _call("work", {}),
            _call("work", {}),
            text_response("recovered"),
        ], {"consecutive_tool_error_guidance": 2}, ToolResult(error="boom")
    raise AssertionError(name)


@pytest.mark.parametrize("name", ["text", "one_tool", "many_tools", "tool_error", "permission_denied", "run_budget", "max_iterations", "structured_success", "structured_failure", "context_compaction", "flash_escalation", "verification_unverified", "tool_error_guidance"])
async def test_sync_and_async_agents_have_normalised_parity(name: str) -> None:
    script, options, tool_value = _scenario(name)
    async_script, async_options, async_tool_value = _scenario(name)
    sync_events: list[str] = []
    async_events: list[str] = []
    sync_bus, async_bus = EventBus(), EventBus()
    sync_bus.subscribe("*", lambda event: sync_events.append(event.type))
    async_bus.subscribe("*", lambda event: async_events.append(event.type))
    sync_results: list[ToolResult] = []
    async_results: list[ToolResult] = []

    def sync_handler(**params: Any) -> ToolResult | str:
        result = tool_value if isinstance(tool_value, ToolResult) else ToolResult(output=tool_value)
        sync_results.append(result)
        return result

    async def async_handler(**params: Any) -> ToolResult | str:
        result = async_tool_value if isinstance(async_tool_value, ToolResult) else ToolResult(output=async_tool_value)
        async_results.append(result)
        return result

    agent_options = {key: value for key, value in options.items() if key not in {"output_schema", "structured_retries", "verify"}}
    agent_options.setdefault("permission_policy", PermissivePolicy())
    sync_tool = MockTool("work", handler=sync_handler)
    async_tool = AsyncMockTool("work", handler=async_handler)
    sync = Agent(llm=MockLLMClient(script), tools=[sync_tool], event_bus=sync_bus, **agent_options)
    async_agent_options = {key: value for key, value in async_options.items() if key not in {"output_schema", "structured_retries", "verify"}}
    async_agent_options.setdefault("permission_policy", PermissivePolicy())
    if name == "flash_escalation":
        async_agent_options["classifier"] = _AsyncFlashClassifier()
    asynchronous = AsyncAgent(llm=AsyncMockLLMClient(async_script), tools=[async_tool], event_bus=async_bus, **async_agent_options)
    run_options = {key: value for key, value in options.items() if key in {"output_schema", "structured_retries", "verify"}}
    async_run_options = {key: value for key, value in async_options.items() if key in {"output_schema", "structured_retries", "verify"}}
    sync_final = sync.run("parity", **run_options)
    async_final = await asynchronous.run("parity", **async_run_options)

    assert _normalise(sync, sync_events, sync_tool.calls, sync_results, sync_final) == _normalise(asynchronous, async_events, async_tool.calls, async_results, async_final)


async def test_sync_and_async_cancel_have_normalised_parity() -> None:
    # A response callback cancels after the turn has started; both loops check
    # cancellation before executing the requested tool and preserve valid history.
    sync_events: list[str] = []
    async_events: list[str] = []
    sync_bus, async_bus = EventBus(), EventBus()
    sync_bus.subscribe("*", lambda event: sync_events.append(event.type))
    async_bus.subscribe("*", lambda event: async_events.append(event.type))
    sync_holder: dict[str, Agent] = {}
    async_holder: dict[str, AsyncAgent] = {}

    def cancel_sync(*_: Any) -> LLMResponse:
        sync_holder["agent"].cancel()
        return _call("work", {})

    async def cancel_async(*_: Any) -> LLMResponse:
        async_holder["agent"].cancel()
        return _call("work", {})

    sync_tool, async_tool = MockTool("work", result="unused"), AsyncMockTool("work", result="unused")
    sync = Agent(llm=MockLLMClient([cancel_sync]), tools=[sync_tool], event_bus=sync_bus, permission_policy=PermissivePolicy())
    asynchronous = AsyncAgent(llm=AsyncMockLLMClient([cancel_async]), tools=[async_tool], event_bus=async_bus, permission_policy=PermissivePolicy())
    sync_holder["agent"], async_holder["agent"] = sync, asynchronous
    sync_final, async_final = sync.run("cancel"), await asynchronous.run("cancel")

    assert _normalise(sync, sync_events, sync_tool.calls, [], sync_final) == _normalise(asynchronous, async_events, async_tool.calls, [], async_final)


async def test_sync_and_async_last_result_parity() -> None:
    """After a normal run both runtimes expose an equivalent AgentResult."""
    sync_tool, async_tool = MockTool("work", result="n/a"), AsyncMockTool("work", result="n/a")
    sync = Agent(llm=MockLLMClient([text_response("done")]), tools=[sync_tool], permission_policy=PermissivePolicy())
    asynchronous = AsyncAgent(llm=AsyncMockLLMClient([text_response("done")]), tools=[async_tool], permission_policy=PermissivePolicy())
    sync_final = sync.run("t")
    async_final = await asynchronous.run("t")

    assert sync_final == async_final == "done"
    assert sync.last_result is not None and asynchronous.last_result is not None
    # Deterministic fields must match; duration is wall-clock so excluded.
    sync_dict = sync.last_result.to_dict()
    async_dict = asynchronous.last_result.to_dict()
    for field in ("final_text", "structured_output", "mode", "usage", "cancelled", "error"):
        assert sync_dict[field] == async_dict[field]
    assert sync_dict["run_id"] and async_dict["run_id"]


async def test_sync_and_async_verification_evidence_parity() -> None:
    """verify=True forces proof; both runtimes agree on the SIGNS of success."""
    proof = '{"changed_files": ["a.py"], "commands_run": ["pytest"], "test_results": {"all": "passed"}}'
    sync = Agent(
        llm=MockLLMClient([text_response(proof)]),
        permission_policy=PermissivePolicy(),
    )
    asynchronous = AsyncAgent(
        llm=AsyncMockLLMClient([text_response(proof)]),
        permission_policy=PermissivePolicy(),
    )
    sync.run("t", verify=True)
    await asynchronous.run("t", verify=True)

    assert sync.verification_evidence is not None
    assert asynchronous.verification_evidence is not None
    assert sync.verification_evidence.to_dict() == asynchronous.verification_evidence.to_dict()
    assert sync.verification_evidence.is_verified()
    assert asynchronous.verification_evidence.is_verified()
