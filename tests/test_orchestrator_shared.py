"""Tests for the runtime-agnostic orchestration helpers (ADR-0001).

These pure functions are the single source of truth used by BOTH the sync and
async agent loops, so a behaviour change here is a behaviour change for both.
"""

from __future__ import annotations

from typing import Any

from kinetic_sdk.agent.budget import RunBudget
from kinetic_sdk.agent.orchestrator import (
    accepts_idempotency_key,
    assistant_content,
    budget_check,
    first_user_message,
    format_tool_output,
    idempotency_key,
    needs_idempotency_key,
    preview,
    system_prompt_append,
    tool_output_for_state,
    verification_problems,
)
from kinetic_sdk.agent.planning import Plan
from kinetic_sdk.context.injection import InjectionGuard
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.hooks.base import HookContext, HookPoint, HookResult
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.testing import MockTool
from kinetic_sdk.tool.base import Tool, ToolResult, ToolRiskLevel
from kinetic_sdk.verify import VerificationEvidence


def _response(content: str = "hi", calls: list[ToolCall] | None = None) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=calls or [])


def test_assistant_content_text_then_tool_blocks() -> None:
    call = ToolCall(id="c1", name="calc", arguments={"n": 1})
    out = assistant_content(_response("thinking", [call]))
    assert out == [
        {"type": "text", "text": "thinking"},
        {"type": "tool_use", "id": "c1", "name": "calc", "input": {"n": 1}},
    ]


def test_assistant_content_empty_text_falls_back_to_plain_content() -> None:
    # Truthy text becomes a text block; only an empty/absent text falls back
    # to the plain (non-block) content value.
    assert assistant_content(_response("hi", [])) == [{"type": "text", "text": "hi"}]
    assert assistant_content(_response("", [])) == ""


def test_format_tool_output_round_trips() -> None:
    assert format_tool_output(ToolResult(output="plain")) == "plain"
    assert format_tool_output(ToolResult(output={"a": 1})) == '{"a": 1}'
    # Error results become a JSON error envelope.
    assert format_tool_output(ToolResult(error="boom")) == '{"error": "boom"}'


def test_tool_output_for_state_fences_when_guard_present() -> None:
    guard = InjectionGuard()
    call = ToolCall(id="c1", name="git", arguments={})
    raw = format_tool_output(ToolResult(output="x"))
    wrapped = tool_output_for_state(call, ToolResult(output="x"), guard)
    assert raw != wrapped
    assert "git" in wrapped
    # No guard -> output passes through unchanged.
    assert tool_output_for_state(call, ToolResult(output="x"), None) == "x"


def test_preview_truncates_and_marks() -> None:
    long = "x" * 500
    assert preview(long, limit=200) == "x" * 200 + "..."
    assert preview("short") == "short"


def test_system_prompt_append_collects_hook_additions_and_plan() -> None:
    plan = Plan(goal="fix tests", steps=("run pytest", "fix failures"))

    def hook(point: HookContext) -> HookResult:
        return HookResult(modified_context={"system_prompt": "keep it simple"})

    # *Hooks only.*
    ctx = HookContext(point=HookPoint.BEFORE_LLM_CALL)
    assert system_prompt_append([hook(ctx)], None) == "keep it simple"
    # Mixed results (empty additions + a plan) => exactly the plan prompt.
    plan_only = system_prompt_append([], plan)
    assert plan_only is not None
    assert plan_only == plan.to_prompt()
    # Plan + hook: hook text appended below the plan prompt.
    combined = system_prompt_append([HookResult(modified_context={"system_prompt": "keep it simple"})], plan)
    assert combined is not None
    assert combined.startswith(plan.to_prompt())
    assert "keep it simple" in combined


class _KeyAwareTool(Tool):
    """Minimal tool whose ``execute`` declares an ``idempotency_key``."""

    name = "keyed"
    description = "tool with an idempotency key"
    parameters: dict = {"type": "object", "properties": {}}
    risk_level = ToolRiskLevel.WRITE

    def execute(self, *, idempotency_key: str | None = None, **params: Any) -> ToolResult:
        return ToolResult(output="ok")


def test_idempotency_helpers_are_deterministic_and_stable() -> None:
    tool = MockTool("write")
    tool.risk_level = ToolRiskLevel.WRITE
    assert accepts_idempotency_key(tool) is False
    assert needs_idempotency_key(tool) is True
    key_a = idempotency_key(tool, {"n": 1}, "run-1")
    key_b = idempotency_key(tool, {"n": 1}, "run-1")
    key_c = idempotency_key(tool, {"n": 2}, "run-1")
    assert key_a == key_b
    assert key_a != key_c
    # The key is a 64-char hex sha256 over tool + arguments + run.
    assert len(key_a) == 64
    assert int(key_a, 16) >= 0
    # A tool whose execute declares the parameter is detected, and WRITE tools
    # without it still get a key computed from the same components.
    assert accepts_idempotency_key(_KeyAwareTool()) is True
    assert needs_idempotency_key(_KeyAwareTool()) is True
    # Non-write tools do not need a key.
    read_tool = MockTool("read")
    read_tool.risk_level = ToolRiskLevel.READ_ONLY
    assert needs_idempotency_key(read_tool) is False


def test_first_user_message_returns_most_recent_text_user_turn() -> None:
    state = ConversationState()
    state.add_user_message("one")
    state.add_user_message("two")
    assert first_user_message(state) == "two"


def test_budget_check_is_none_without_budget() -> None:
    assert budget_check(None) == (None, None)


def test_budget_check_returns_stop_text_when_exhausted() -> None:
    budget = RunBudget(max_total_tokens=10)
    budget.record({"input_tokens": 100})
    details, stop_text = budget_check(budget)
    assert stop_text is not None and stop_text.startswith("Run stopped: budget exceeded")
    assert details is not None and "max_total_tokens" in details


def test_verification_problems_detects_missing_proof() -> None:
    assert verification_problems(None) == ["missing verification evidence"]
    empty = VerificationEvidence()
    assert "changed_files is empty" in verification_problems(empty)
    no_test = VerificationEvidence(changed_files=["a.py"], commands_run=["pytest"], test_results={})
    assert "no successful test result" in verification_problems(no_test)
    weak = VerificationEvidence(changed_files=["a.py"], commands_run=["pytest"], test_results={"all": "passed"})
    assert verification_problems(weak) == []