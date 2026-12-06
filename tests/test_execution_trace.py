"""Tests for the unified execution trace (Phase 3.3)."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.event.bus import Event, EventBus
from kinetic_sdk.observability.execution_trace import (
    ExecutionTrace,
    TraceStore,
    render_trace_markdown,
)


def _bus() -> EventBus:
    return EventBus()


def test_recorder_collects_full_trace():
    bus = _bus()
    tr = ExecutionTrace(bus)
    bus.publish(Event("agent.run_started", {"run_id": "r1", "mode": "max"}))
    bus.publish(Event("agent.classified", {"applied_mode": "max"}))
    bus.publish(Event("agent.tool_call_started", {"name": "calc", "id": "t1"}))
    bus.publish(Event("agent.tool_call_finished", {"name": "calc", "id": "t1", "is_error": False, "output_preview": "42", "duration_seconds": 0.5}))
    bus.publish(Event("agent.tool_call_started", {"name": "boom", "id": "t2"}))
    bus.publish(Event("agent.tool_call_finished", {"name": "boom", "id": "t2", "is_error": True, "output_preview": "err", "duration_seconds": 0.2}))
    bus.publish(Event("security.permission_denied", {"name": "git", "id": "t3", "reason": "not allowed"}))
    bus.publish(Event("agent.tool_retry", {}))
    bus.publish(Event("context.compacted", {}))
    bus.publish(Event("llm.usage", {"usage": {"input_tokens": 100, "output_tokens": 50, "cost_usd": 0.001}}))
    bus.publish(Event("agent.run_finished", {"final_text": "done"}))
    rec = tr.record
    assert rec.run_id == "r1"
    assert rec.mode == "max"
    assert len(rec.tools) == 2
    assert rec.tools[0]["state"] == "completed"
    assert rec.tools[1]["state"] == "failed"
    assert rec.retries == 1
    assert rec.compactions == 1
    assert len(rec.permission_decisions) == 1
    assert rec.usage["input_tokens"] == 100
    assert rec.usage["cost_usd"] == 0.001
    assert rec.final_text == "done"
    assert rec.finished_at is not None
    tr.detach()


def test_clipping_and_bad_usage():
    bus = _bus()
    tr = ExecutionTrace(bus, max_tool_preview=10)
    bus.publish(Event("agent.run_started", {"run_id": "r"}))
    bus.publish(Event("agent.tool_call_started", {"name": "x", "id": "t"}))
    bus.publish(Event("agent.tool_call_finished", {"name": "x", "id": "t", "output_preview": "a" * 50}))
    bus.publish(Event("llm.usage", {"usage": {"input_tokens": "nan", "output_tokens": -5, "cost_usd": float("nan")}}))
    bus.publish(Event("agent.run_finished", {"final_text": "b" * 3000}))
    assert tr.record.tools[0]["output_preview"].endswith("…")
    assert len(tr.record.final_text) <= 2001
    # NaN / negative usage must not corrupt the totals
    assert tr.record.usage.get("input_tokens", 0) == 0
    assert tr.record.usage.get("output_tokens", 0) == 0
    assert tr.record.usage.get("cost_usd", 0) == 0
    tr.detach()


def test_store_add_get_last_and_jsonl(tmp_path):
    store = TraceStore(str(tmp_path / "traces.jsonl"))
    rec = ExecutionTrace(_bus()).record
    rec.run_id = "r1"
    rec.mode = "max"
    store.add(rec)
    assert store.get("r1")["run_id"] == "r1"
    assert store.last()["run_id"] == "r1"
    entries = TraceStore.read(str(tmp_path / "traces.jsonl"))
    assert len(entries) == 1
    assert entries[0]["run_id"] == "r1"


def test_render_trace_markdown():
    payload = {
        "run_id": "r1", "mode": "max", "model": "gpt-4o", "provider": "OpenAI",
        "duration_seconds": 1.2, "usage": {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.0},
        "tools": [{"name": "calc", "state": "completed", "duration_seconds": 0.5}],
        "permission_decisions": [{"name": "git", "allowed": False}],
    }
    md = render_trace_markdown(payload)
    assert "r1" in md
    assert "gpt-4o" in md and "calc" in md and "completed" in md


# --- TUI /trace wiring -----------------------------------------------------

def _agent():
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.testing import MockLLMClient, text_response

    return Agent(llm=MockLLMClient([text_response("hi")]), tools=[])


@pytest.mark.asyncio
async def test_slash_trace_after_run():
    from kinetic_sdk.cli.tui import KineticTuiApp
    from kinetic_sdk.cli.tui.screens import ChatScreen

    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(); await asyncio.sleep(0.05)
        await pilot.press("enter"); await pilot.pause(); await asyncio.sleep(0.05)
        assert isinstance(app.screen, ChatScreen)
        composer = app.screen.query_one("#composer-input")
        composer.text = "hi"; await pilot.press("enter")
        await asyncio.sleep(0.6); await pilot.pause()
        # a run happened -> trace was stored
        assert app.trace_store.last() is not None
        composer.text = "/trace"; await pilot.press("enter")
        await asyncio.sleep(0.2); await pilot.pause()
        texts = []
        for w in app.screen.query_one("#chat-view").children:
            texts.append(getattr(w, "_text", "") or "")
        joined = "\n".join(texts)
        assert "run:" in joined


def test_cli_trace_command(tmp_path, capsys):
    import argparse

    from kinetic_sdk.cli import main as cli_main

    path = tmp_path / "traces.jsonl"
    store = TraceStore(str(path))
    rec = ExecutionTrace(_bus()).record
    rec.run_id = "abc123"
    rec.model = "gpt-4o"
    store.add(rec)
    args = argparse.Namespace(path=str(path), run_id=None, lines=1)
    assert cli_main.cmd_trace(args) == 0
    out = capsys.readouterr().out
    assert "abc123" in out
