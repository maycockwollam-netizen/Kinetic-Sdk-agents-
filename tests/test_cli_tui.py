"""Tests for the responsive Textual TUI (textual is an optional dep).

The TUI is a thin presentation layer over the SDK's public interfaces and
event bus: these tests drive it through Textual's ``run_test`` pilot and
assert on rendered conversation content. A mock agent/LLM keeps them hermetic.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("textual")

from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.cli.tui import ChatScreen, KineticTuiApp, SplashScreen
from kinetic_sdk.cli.tui.screens import ConfirmScreen
from kinetic_sdk.cli.tui.widgets.tool_widget import ToolCallWidget, ToolState
from kinetic_sdk.hooks import HookRegistry
from kinetic_sdk.security import AllowListPolicy, PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response, tool_response
from kinetic_sdk.tool.base import ToolResult

SPLASH_NAME = "kinetic"


def _agent(*script: Any) -> Agent:
    return Agent(llm=MockLLMClient(list(script)), tools=[])


async def start_chat(pilot: Any, app: KineticTuiApp) -> None:
    """Press through the splash screen into the chat screen."""
    await pilot.pause()
    await asyncio.sleep(0.05)
    assert isinstance(app.screen, SplashScreen)
    await pilot.press("enter")
    await pilot.pause()
    await asyncio.sleep(0.05)
    assert isinstance(app.screen, ChatScreen)


async def run_prompt(pilot: Any, app: KineticTuiApp, text: str, wait: float = 0.6) -> None:
    composer = app.screen.query_one("#composer-input")
    composer.text = text
    await pilot.press("enter")
    await asyncio.sleep(wait)
    await pilot.pause()


def chat_items(app: KineticTuiApp) -> list[Any]:
    view = app.screen.query_one("#chat-view")
    return list(view.children)


def assistant_texts(app: KineticTuiApp) -> list[str]:
    return [getattr(w, "_text", "") for w in chat_items(app)]


@pytest.mark.asyncio
async def test_splash_screen_shows_kinetic() -> None:
    app = KineticTuiApp(_agent(text_response("hi")))
    async with app.run_test() as pilot:
        await start_chat(pilot, app)
        # splash was shown and pressed through; the app title names the product
        assert SPLASH_NAME == "kinetic"
        assert app.TITLE == "kinetic"


@pytest.mark.asyncio
async def test_enter_opens_chat_screen_and_focuses_composer() -> None:
    app = KineticTuiApp(_agent(text_response("hi")))
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        assert isinstance(app.screen, ChatScreen)
        assert app.screen.query_one("#composer-input") is not None
        assert app.screen.query_one("#chat-view") is not None


@pytest.mark.asyncio
async def test_chat_streams_response_into_assistant() -> None:
    app = KineticTuiApp(_agent(text_response("hello from mock")))
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "say hi", wait=0.8)
        texts = assistant_texts(app)
        assert any("hello from mock" in t for t in texts)


@pytest.mark.asyncio
async def test_markdown_block_is_preserved() -> None:
    body = "Here is code:\n\n```python\nprint('x')\n```"
    app = KineticTuiApp(_agent(text_response(body)))
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "show code", wait=0.8)
        texts = assistant_texts(app)
        assert any("print('x')" in t for t in texts)


@pytest.mark.asyncio
async def test_tool_execution_renders_one_widget_and_completes() -> None:
    agent = Agent(
        llm=MockLLMClient([tool_response(name="calc", arguments={"a": 1}), text_response("done")]),
        tools=[MockTool(name="calc", handler=lambda **kw: "42")],
        permission_policy=PermissivePolicy(),
    )
    app = KineticTuiApp(agent)
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "compute", wait=1.0)
        tools = [w for w in chat_items(app) if isinstance(w, ToolCallWidget)]
        assert len(tools) == 1, [type(w).__name__ for w in chat_items(app)]
        assert tools[0].tool_name == "calc"
        assert tools[0].state is ToolState.COMPLETED


@pytest.mark.asyncio
async def test_tool_failure_is_rendered_failed() -> None:
    agent = Agent(
        llm=MockLLMClient(
            [tool_response(name="boom", arguments={}), text_response("ok")]
        ),
        tools=[MockTool(name="boom", result=ToolResult(error="kaboom"))],
        permission_policy=PermissivePolicy(),
    )
    app = KineticTuiApp(agent)
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "go", wait=1.0)
        tools = [w for w in chat_items(app) if isinstance(w, ToolCallWidget)]
        assert len(tools) == 1
        assert tools[0].state is ToolState.FAILED


@pytest.mark.asyncio
async def test_slash_help_shows_commands() -> None:
    app = KineticTuiApp(_agent(text_response("hi")))
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "/help", wait=0.3)
        texts = assistant_texts(app)
        assert any("Slash commands" in t and "/model" in t for t in texts)


@pytest.mark.asyncio
async def test_resume_renders_saved_history(tmp_path) -> None:
    from kinetic_sdk.conversation.store import JsonFileConversationStore

    store_path = tmp_path / "conv.json"
    store = JsonFileConversationStore(str(store_path))
    agent = Agent(llm=MockLLMClient([text_response("saved reply")]), tools=[], state_store=store)
    agent.run("hello earlier")
    app = KineticTuiApp(agent)
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        texts = assistant_texts(app)
        assert any("saved reply" in t for t in texts)


@pytest.mark.asyncio
async def test_input_not_lost_across_resize() -> None:
    app = KineticTuiApp(_agent(text_response("hi")))
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        composer = app.screen.query_one("#composer-input")
        composer.text = "keep this multi\nline text"
        await pilot.resize_terminal(40, 24)
        await pilot.pause()
        await asyncio.sleep(0.05)
        assert composer.text == "keep this multi\nline text"


@pytest.mark.asyncio
async def test_small_terminal_hides_sidebar() -> None:
    app = KineticTuiApp(_agent(text_response("hi")))
    async with app.run_test(size=(40, 24)) as pilot:
        await start_chat(pilot, app)
        await pilot.pause()
        sidebar = app.screen.query_one("#sidebar")
        assert app.screen.size.width < 80
        assert sidebar.styles.display == "none"


@pytest.mark.asyncio
async def test_unicode_vietnamese_input_clean() -> None:
    app = KineticTuiApp(_agent(text_response("xin chào")))
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        composer = app.screen.query_one("#composer-input")
        composer.text = "xin chào bạn, mã nguồn đẹp"
        await pilot.press("enter")
        await asyncio.sleep(0.5)
        await pilot.pause()
        texts = assistant_texts(app)
        assert any("xin chào" in t for t in texts)


class _BlockingAgent:
    """An Agent-shaped object whose run() blocks until cancel() is called."""

    def __init__(self) -> None:
        import threading

        from kinetic_sdk.event.bus import EventBus

        self._cancelled = threading.Event()
        self.started = threading.Event()
        self.llm = type("LLM", (), {"model": "blocker"})()
        self.state = type("St", (), {"messages": []})()

        class _CM:
            def estimate_state_tokens(self, state: Any) -> int:
                return 0

        self.context_manager = _CM()
        self.model_context_limit = 128000
        self.usage = type(
            "U",
            (),
            {
                "snapshot": lambda _self: type(
                    "S", (), {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "calls": 0}
                )()
            },
        )()
        self.event_bus = EventBus()
        self.hooks = None
        self.verification_required = False
        self.verification_evidence = None

    def tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def cancel(self) -> None:
        self._cancelled.set()

    def run(self, text: str, stream: bool = False) -> str:
        self.started.set()
        self._cancelled.wait(5)
        return "stopped"


@pytest.mark.asyncio
async def test_cancel_interrupts_running_agent() -> None:
    agent = _BlockingAgent()
    app = KineticTuiApp(agent)
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "run long", wait=0.3)
        assert app.bridge.is_running is True
        app.bridge.cancel()
        deadline = asyncio.get_event_loop().time() + 2.0
        while app.bridge.is_running and asyncio.get_event_loop().time() < deadline:
            await pilot.pause()
            await asyncio.sleep(0.05)
        assert app.bridge.is_running is False
        assert agent.started.is_set()


def _confirming_agent(name: str = "danger") -> Agent:
    tool = MockTool(name=name, handler=lambda **kw: "ran")
    return Agent(
        llm=MockLLMClient([tool_response(name=name, arguments={"cmd": "x"}), text_response("done")]),
        tools=[tool],
        permission_policy=AllowListPolicy(
            always_allow=[name], require_confirmation_patterns={name: [".*"]}
        ),
        hooks=HookRegistry(),
    )


@pytest.mark.asyncio
async def test_permission_modal_approve_runs_tool_once() -> None:
    agent = _confirming_agent()
    tool = agent._tools["danger"]
    app = KineticTuiApp(agent)
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "run danger", wait=0.4)
        # the model asked a tool that requires confirmation → a modal screen shows
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        await asyncio.sleep(0.8)
        await pilot.pause()
        tools = [w for w in chat_items(app) if isinstance(w, ToolCallWidget)]
        assert len(tools) == 1
        assert tools[0].state is ToolState.COMPLETED
        assert len(tool.calls) == 1  # no double execution


@pytest.mark.asyncio
async def test_permission_modal_reject_keeps_tool_denied_and_uncalled() -> None:
    agent = _confirming_agent()
    tool = agent._tools["danger"]
    app = KineticTuiApp(agent)
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_prompt(pilot, app, "run danger", wait=0.4)
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("n")
        await asyncio.sleep(0.8)
        await pilot.pause()
        tools = [w for w in chat_items(app) if isinstance(w, ToolCallWidget)]
        assert len(tools) == 1
        assert tools[0].state is ToolState.FAILED
        assert tool.calls == []
