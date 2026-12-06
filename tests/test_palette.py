"""Tests for the Phase 6 command palette (Textual command provider)."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("textual")

from kinetic_sdk.cli.tui import KineticTuiApp
from kinetic_sdk.cli.tui.palette import KineticCommands, build_palette_entries


def _agent():
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.testing import MockLLMClient, text_response

    return Agent(llm=MockLLMClient([text_response("hi")]), tools=[])


@pytest.mark.asyncio
async def test_palette_entries_include_commands():
    app = KineticTuiApp(_agent())
    entries = build_palette_entries(app)
    labels = [e.label for e in entries]
    assert "/help" in labels and "/connect" in labels
    assert any(e.category == "command" for e in entries)


@pytest.mark.asyncio
async def test_palette_provider_search():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        provider = KineticCommands(screen=app.chat_screen, match_style=None)
        hits = [h async for h in provider.search("connect")]
    assert hits, "search('connect') should return matches"
    assert any("connect" in h.text for h in hits)


@pytest.mark.asyncio
async def test_palette_provider_discover():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        provider = KineticCommands(screen=app.chat_screen, match_style=None)
        discovered = [h async for h in provider.discover()]
    assert discovered
    assert any(h.text for h in discovered)


@pytest.mark.asyncio
async def test_ctrl_p_opens_palette_without_crash():
    from kinetic_sdk.cli.tui.screens import ChatScreen

    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await asyncio.sleep(0.05)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ChatScreen)
        await pilot.press("ctrl+p")
        await pilot.pause()
        # Textual's built-in command palette is now active (no crash)
        assert app.screen is not None
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, ChatScreen)
