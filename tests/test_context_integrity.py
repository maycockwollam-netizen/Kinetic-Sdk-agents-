"""Regression tests for Context Engine integrity, token reserves and counter.

Covers: conversation-history validation invariants, output/system token
reserves in compaction, and the recommended default token counter.
"""

from __future__ import annotations

import pytest

from kinetic_sdk.context import (
    RustTokenCounter,
    SimpleTruncateContextManager,
    default_token_counter,
    validate_messages,
    validate_state,
)
from kinetic_sdk.conversation.state import ConversationState


def _user(text: str) -> dict:
    return {"role": "user", "content": text}


def _assistant_use(call_id: str) -> dict:
    return {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": call_id, "name": "calc", "input": {}},
        ],
    }


def _tool_result_msg(call_id: str) -> dict:
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": call_id, "content": "42"}],
    }


# --- integrity validation -------------------------------------------------


def test_validate_messages_ok_on_valid_history():
    history = [_user("task"), _assistant_use("c1"), _tool_result_msg("c1"), _user("done")]
    assert validate_messages(history) == []


def test_validate_messages_flags_orphaned_tool_result():
    history = [_user("task"), _tool_result_msg("ghost")]
    problems = validate_messages(history)
    assert any("orphaned" in p and "ghost" in p for p in problems)


def test_validate_messages_flags_dangling_tool_use():
    history = [_user("task"), _assistant_use("c1")]
    problems = validate_messages(history)
    assert any("dangling" in p and "c1" in p for p in problems)


def test_validate_messages_flags_interleaved_tool_result():
    history = [
        _user("task"),
        _assistant_use("c1"),
        _user("interruption"),
        _tool_result_msg("c1"),
    ]
    problems = validate_messages(history)
    assert any("interleaved" in p or "unrelated" in p for p in problems)


def test_validate_messages_parallel_group_is_valid():
    # One assistant turn with N tool_use, then N tool_result messages.
    history = [
        _user("task"),
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "t", "input": {}},
                {"type": "tool_use", "id": "b", "name": "t", "input": {}},
            ],
        },
        _tool_result_msg("a"),
        _tool_result_msg("b"),
    ]
    assert validate_messages(history) == []


def test_validate_state_uses_messages():
    state = ConversationState(system_prompt="sys")
    state.messages.append(_tool_result_msg("ghost"))
    assert any("orphaned" in p for p in validate_state(state))


# --- token reserves in compaction ------------------------------------------


def _state_with_estimated_tokens(estimated: int) -> ConversationState:
    state = ConversationState(system_prompt="sys")
    # len//4 heuristic => chars = estimated*4 (minus the tiny "sys" system prompt).
    state.messages.append(_user("x" * (estimated * 4)))
    return state


def test_reserves_trigger_compaction_earlier():
    from kinetic_sdk.context import estimate_tokens

    limit = 10_000
    # ~7000 estimated tokens: below the 80%% window (8000) with no reserve,
    # above it once 2500 tokens are reserved (effective window 7500 -> 6000).
    state = _state_with_estimated_tokens(7000)
    no_reserve = SimpleTruncateContextManager(safety_threshold=0.8, token_counter=estimate_tokens)
    reserve = SimpleTruncateContextManager(
        safety_threshold=0.8,
        output_token_reserve=2000,
        system_token_reserve=500,
        token_counter=estimate_tokens,
    )
    assert not no_reserve.should_compact(state, limit)  # below threshold without reserves
    assert reserve.should_compact(state, limit)  # reserves shrink the window -> triggers


def test_zero_reserves_preserve_historical_behaviour():
    from kinetic_sdk.context import estimate_tokens

    limit = 10_000
    state = _state_with_estimated_tokens(7000)
    plain = SimpleTruncateContextManager(token_counter=estimate_tokens)
    explicit = SimpleTruncateContextManager(
        output_token_reserve=0, system_token_reserve=0, token_counter=estimate_tokens
    )
    assert plain.should_compact(state, limit) == explicit.should_compact(state, limit)


def test_reserves_reject_negative():
    with pytest.raises(ValueError):
        SimpleTruncateContextManager(output_token_reserve=-1)
    with pytest.raises(ValueError):
        SimpleTruncateContextManager(system_token_reserve=-5)


# --- agent wiring: integrity event on corrupted history --------------------


def test_agent_emits_integrity_failed_on_corrupted_history():
    from kinetic_sdk import Agent
    from kinetic_sdk.observability import InMemoryObservabilityLogger
    from kinetic_sdk.security import PermissivePolicy
    from kinetic_sdk.testing import MockLLMClient, text_response

    agent = Agent(
        llm=MockLLMClient([text_response("hi")]),
        permission_policy=PermissivePolicy(),
        observability_logger=InMemoryObservabilityLogger(),
    )
    # Corrupt the history with a tool_result that has no matching tool_use.
    agent.state.messages.append(_tool_result_msg("ghost"))
    finalized = agent.run("hello")
    assert finalized.strip() == "hi"
    logger = agent.observability_logger
    events = logger.get_events("context.integrity_failed")
    assert events, "expected context.integrity_failed event"
    assert "ghost" in events[0]["payload"]["problems"][0]


def test_agent_valid_history_no_integrity_event():
    from kinetic_sdk import Agent
    from kinetic_sdk.observability import InMemoryObservabilityLogger
    from kinetic_sdk.security import PermissivePolicy
    from kinetic_sdk.testing import MockLLMClient, text_response

    agent = Agent(
        llm=MockLLMClient([text_response("hi")]),
        permission_policy=PermissivePolicy(),
        observability_logger=InMemoryObservabilityLogger(),
    )
    agent.run("hello")
    assert agent.observability_logger.get_events("context.integrity_failed") == []


# --- P0 Token counter wiring ---------------------------------------------


def test_default_counter_is_wired_to_real_tokenizer():
    from kinetic_sdk.context import SimpleTruncateContextManager, estimate_tokens

    winit = "Xin chào, đây là một câu tiếng Việt đầy đủ dấu."
    state = ConversationState(system_prompt="sys")
    state.messages.append(_user(winit))
    default = SimpleTruncateContextManager()  # <-- wired default (Rust BPE), not char/4
    heuristic = SimpleTruncateContextManager(token_counter=estimate_tokens)
    # Real BPE splits Vietnamese into more tokens than len//4 suggests.
    assert default.estimate_state_tokens(state) > heuristic.estimate_state_tokens(state)


def test_custom_token_counter_injected_is_respected():
    from kinetic_sdk.context import SimpleTruncateContextManager

    calls = []
    manager = SimpleTruncateContextManager(token_counter=lambda t: (calls.append(len(t)), len(t))[1])
    state = _state_with_estimated_tokens(10)
    manager.estimate_state_tokens(state)
    assert calls, "custom token_counter must be used by estimation"


def test_default_counter_not_created_when_custom_injected():
    # When a caller injects a counter, the module default must NOT shadow it.
    from kinetic_sdk.context import SimpleTruncateContextManager, estimate_tokens
    from kinetic_sdk.context import manager as _cm

    manager = SimpleTruncateContextManager(token_counter=estimate_tokens)
    assert manager.token_counter is not None and manager.token_counter is not _cm._DEFAULT_COUNTER


# --- P0 Assembly ----------------------------------------------------------


def test_classify_message_original_summary_memory():
    from kinetic_sdk.context import classify_message

    assert classify_message({"role": "user", "content": "plain task"}) == "original"
    assert classify_message({"role": "assistant", "content": []}) == "other"
    assert classify_message({"role": "user", "content": "[Recalled memories]\n- x"}) == "memory"
    assert classify_message({"role": "user", "content": "[5 tin nhắn trước đó đã được tóm tắt: ...]"}) == "summary"
    assert classify_message({"role": "user", "content": "[3 tin nhắn trước đó đã được rút gọn]"}) == "summary"


def test_build_system_prompt_matches_historical_behaviour():
    from kinetic_sdk.context import build_system_prompt

    assert build_system_prompt("sys", None) == "sys"
    assert build_system_prompt(None, "task") == "task"
    assert build_system_prompt("sys", "task") == "sys\n\ntask"
    assert build_system_prompt("", None) == ""


def test_assemble_request_deterministic_and_matches_for_llm():
    from kinetic_sdk.context import assemble_request

    state = ConversationState(system_prompt="sys")
    state.messages.append(_user("hello"))
    state.messages.append({"role": "user", "content": "[Recalled memories]\nremember"})
    system, messages, stats = assemble_request(state)
    # Same messages as for_llm + system append parity.
    assert [m["content"] for m in messages] == [m["content"] for m in state.for_llm()[1]]
    assert system == "sys"
    assert stats["memory"] == 1 and stats["original"] == 1
    # Deterministic: two calls identical.
    assert assemble_request(state) == (system, messages, stats)
    # Priority: system appended deterministically with a task append.
    sys2, *_ = assemble_request(state, task_append="plan")
    assert sys2 == "sys\n\nplan"


def test_structured_summary_carries_done_remaining():
    from kinetic_sdk.context import StructuredSummary

    s = StructuredSummary(
        work_done=["refactored X"],
        work_remaining=["test Y"],
        pending_tool_calls=["run tests"],
    )
    assert s.work_done == ["refactored X"]
    assert s.work_remaining == ["test Y"]
    assert s.pending_tool_calls == ["run tests"]
    # New fields flow through from_value / merged / limited.
    parsed = StructuredSummary.from_value(
        {"work_done": ["a"], "work_remaining": ["b"], "open_questions": []}
    )
    assert parsed is not None and parsed.work_done == ["a"] and parsed.work_remaining == ["b"]
    merged = s.merged(StructuredSummary(work_done=["new"], work_remaining=[]))
    assert "new" in merged.work_done and "refactored X" in merged.work_done
    assert "Đã hoàn thành" in s.to_prompt() and "Chưa hoàn thành" in s.to_prompt()


# --- P1 Message classification (structural) --------------------------------


def _img_block() -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}}


def test_content_kind_recognises_structured_blocks():
    from kinetic_sdk.context import content_kind

    assert content_kind(_user("plain")) == "text"
    assert content_kind({"role": "user", "content": "   "}) == "empty"
    assert content_kind({"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "t", "input": {}}]}) == "tool_use"
    assert content_kind(_tool_result_msg("1")) == "tool_result"
    assert content_kind({"role": "user", "content": [_img_block()]}) == "image"
    assert content_kind({"role": "user", "content": [_img_block(), {"type": "text", "text": "x"}]}) == "multimodal"
    assert content_kind({"role": "user", "content": [{"type": "tool_use", "id": "1", "name": "t", "input": {}}, {"type": "tool_result", "tool_use_id": "1", "content": ""}]}) == "mixed"


def test_classify_message_tool_and_image_are_original():
    from kinetic_sdk.context import classify_message

    assert classify_message({"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "t", "input": {}}]}) == "original"
    assert classify_message(_tool_result_msg("1")) == "original"
    assert classify_message({"role": "user", "content": [_img_block(), {"type": "text", "text": "x"}]}) == "original"


def test_classify_message_uses_structured_compaction_metadata():
    from kinetic_sdk.context import classify_message

    # Structural metadata wins over content (which may be arbitrary text).
    assert classify_message({"role": "user", "content": "anything here", "_compaction": True}) == "summary"
    assert classify_message({"role": "user", "content": "x", "metadata": {"_compaction": True}}) == "summary"
    # No marker, no metadata -> NOT summary.
    assert classify_message({"role": "user", "content": "x", "metadata": {"_compaction": False}}) != "summary"


def test_classify_message_empty_stub_is_other():
    from kinetic_sdk.context import classify_message

    assert classify_message({"role": "assistant", "content": []}) == "other"
    assert classify_message({"role": "user", "content": None}) == "other"


# --- P1 Context priority invariants ---------------------------------------


def test_budgeting_does_not_drop_system_or_user_constraints():
    from kinetic_sdk.context import SimpleTruncateContextManager

    state = ConversationState(system_prompt="system: be careful")
    state.messages.append(_user("task constraint: never delete files"))
    for i in range(12):
        state.messages.append(_user(f"filler {i}"))
    manager = SimpleTruncateContextManager(keep_last_tool_results=5)
    compacted = manager.compact(state)
    # System prompt untouched.
    assert compacted.system_prompt == "system: be careful"
    # User guidance (task constraints) preserved via keep_user_messages.
    assert any("never delete files" in (m.get("content") or "") for m in compacted.messages)


def test_assembly_system_and_task_append_preserved():
    from kinetic_sdk.context import assemble_request

    state = ConversationState(system_prompt="sys")
    state.messages.append(_user("task"))
    system, messages, _ = assemble_request(state, task_append="constraint")
    assert system == "sys\n\nconstraint"
    assert [m["content"] for m in messages] == [m["content"] for m in state.for_llm()[1]]


def test_compaction_keeps_recent_tool_group_when_rejecting_middle():
    from kinetic_sdk.context import SimpleTruncateContextManager

    state = ConversationState(system_prompt="sys")
    state.messages.append(_user("start"))
    for i in range(20):
        state.messages.append(_user(f"filler {i}"))
    state.messages.append(
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "t", "input": {}}]}
    )
    state.messages.append(_tool_result_msg("a"))
    mgr = SimpleTruncateContextManager()
    compacted = mgr.compact(state)
    # The recent tool call/result pair survives (tail protection + group integrity).
    from kinetic_sdk.context.validation import _tool_use_ids

    assert {"a"} <= {i for m in compacted.messages for i in _tool_use_ids(m)}
    assert validate_messages(compacted.messages) == []


# --- GĐ5 regression scenarios ----------------------------------------------


def test_budget_exhausted_triggers_compaction():
    from kinetic_sdk.context import estimate_tokens

    limit = 10_000
    state = _state_with_estimated_tokens(9_000)  # > 80% of the window
    manager = SimpleTruncateContextManager(token_counter=estimate_tokens)
    assert manager.should_compact(state, limit) is True


def test_compaction_preserves_parallel_group_integrity():
    from kinetic_sdk.context import SimpleTruncateContextManager

    state = ConversationState(system_prompt="sys")
    state.messages.append(_user("task"))
    # A middle span to elide, then a protected parallel tail group.
    for i in range(10):
        state.messages.append(_user(f"filler {i}"))
    state.messages.append(
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "t", "input": {}},
                {"type": "tool_use", "id": "b", "name": "t", "input": {}},
            ],
        }
    )
    state.messages.append(_tool_result_msg("a"))
    state.messages.append(_tool_result_msg("b"))
    manager = SimpleTruncateContextManager(keep_last_tool_results=5)
    compacted = manager.compact(state)
    assert validate_messages(compacted.messages) == []
    # The parallel group (a+b) survived compaction intact.
    from kinetic_sdk.context.validation import _tool_result_ids, _tool_use_ids

    uses = {i for m in compacted.messages for i in _tool_use_ids(m)}
    results = {i for m in compacted.messages for i in _tool_result_ids(m)}
    assert {"a", "b"} <= uses
    assert {"a", "b"} <= results


def test_summarizer_failure_falls_back_to_truncation():
    from kinetic_sdk.context import SummarizingContextManager

    class _BoomSummarizer:
        def summarize(self, messages):  # pragma: no cover - always raises
            raise RuntimeError("provider down")

    state = ConversationState(system_prompt="sys")
    state.messages.append(_user("task"))
    for i in range(8):
        state.messages.append(_user(f"history {i}"))

    manager = SummarizingContextManager(summarizer=_BoomSummarizer())
    compacted = manager.compact(state)
    # Compaction must succeed (safe truncation fallback), not crash.
    assert compacted.messages, "fallback must still produce a valid history"


# --- default token counter --------------------------------------------------


def test_default_token_counter_returns_callable_and_counts():
    counter = default_token_counter()
    assert callable(counter)
    assert RustTokenCounter  # bundled real tokenizer is what the default prefers
    assert counter("") >= 1
    assert counter("hello world") >= 1