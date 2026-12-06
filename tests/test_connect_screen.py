"""Tests for the ``/connect`` provider-setup TUI modal."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

pytest.importorskip("textual")

from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.cli import secrets
from kinetic_sdk.cli.tui import KineticTuiApp
from kinetic_sdk.cli.tui.connect_screen import ConnectScreen
from kinetic_sdk.cli.tui.screens import ChatScreen
from kinetic_sdk.testing import MockLLMClient, text_response


def _agent() -> Agent:
    return Agent(llm=MockLLMClient([text_response("hi")]), tools=[])


def _texts(app: KineticTuiApp) -> str:
    parts = []
    for w in app.screen.query_one("#chat-view").children:
        parts.append(getattr(w, "_text", "") or str(w.render()))
    return "\n".join(parts)


def _isolated(tmp_path, monkeypatch) -> tuple[Any, Any]:
    """Point config + secrets at a temp dir; return (config_path, secrets_path)."""
    config_path = tmp_path / "config.json"
    project_config = tmp_path / "project.json"
    secrets_path = tmp_path / "secrets.json"
    monkeypatch.setattr("kinetic_sdk.cli.main.CONFIG_DIR", tmp_path)
    monkeypatch.setattr("kinetic_sdk.cli.main.CONFIG_FILE", config_path)
    monkeypatch.setattr("kinetic_sdk.cli.main.PROJECT_CONFIG", project_config)
    monkeypatch.setattr(secrets, "SECRETS_FILE", secrets_path)
    return config_path, secrets_path


async def start_chat(pilot: Any, app: KineticTuiApp) -> None:
    await pilot.pause()
    await asyncio.sleep(0.05)
    await pilot.press("enter")
    await pilot.pause()
    await asyncio.sleep(0.05)
    assert isinstance(app.screen, ChatScreen)


async def run_slash(pilot: Any, app: KineticTuiApp, text: str) -> None:
    composer = app.screen.query_one("#composer-input")
    composer.text = text
    await pilot.press("enter")
    await asyncio.sleep(0.2)
    await pilot.pause()


@pytest.mark.asyncio
async def test_slash_connect_opens_modal():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        assert isinstance(app.screen, ConnectScreen)
        assert app.screen.query_one("#connect-provider") is not None
        assert app.screen.query_one("#connect-api-key") is not None


@pytest.mark.asyncio
async def test_escape_closes_modal_without_saving():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        assert isinstance(app.screen, ConnectScreen)
        await pilot.press("escape")
        await pilot.pause()
        await asyncio.sleep(0.05)
        assert isinstance(app.screen, ChatScreen)


@pytest.mark.asyncio
async def test_api_key_is_masked_and_toggleable():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        screen = app.screen
        assert screen.query_one("#connect-api-key").password is True
        assert screen.api_input.password is True
        screen._toggle_key()  # Show
        assert screen.api_input.password is False
        assert "Hide" in str(screen.toggle_button.label)
        screen._toggle_key()  # Hide
        assert screen.api_input.password is True
        assert "Show" in str(screen.toggle_button.label)


@pytest.mark.asyncio
async def test_provider_selection_prefills_fields():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        screen = app.screen
        screen.provider_name = "Anthropic"
        screen._sync_fields_from_provider(overwrite=True)
        assert screen.base_url_input.value == "https://api.anthropic.com"
        assert "claude" in screen.model_input.value
        # custom provider clears defaults
        screen.provider_name = "Custom OpenAI-compatible"
        screen._sync_fields_from_provider(overwrite=True)
        assert screen.base_url_input.value == ""
        assert screen.model_input.value == ""


@pytest.mark.asyncio
async def test_narrow_terminal_renders_unbroken():
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(45, 22)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        assert isinstance(app.screen, ConnectScreen)
        card = app.screen.query_one("#connect-card")
        assert card is not None
        await pilot.pause()


@pytest.mark.asyncio
async def test_save_persists_config_and_secret_no_key_in_config(tmp_path, monkeypatch):
    config_path, secrets_path = _isolated(tmp_path, monkeypatch)
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        screen = app.screen
        screen.provider_name = "OpenAI"
        screen.base_url_input.value = "https://api.openai.com/v1"
        screen.model_input.value = "gpt-4o"
        screen.api_input.value = "sk-super-secret"
        screen._save()
        await asyncio.sleep(0.1)
        await pilot.pause()
    # config contains the non-secret bits only
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["model"] == "gpt-4o"
    assert config["provider"] == "OpenAI"
    assert config["base_url"] == "https://api.openai.com/v1"
    assert "sk-super-secret" not in config_path.read_text(encoding="utf-8")
    # secret lives in the 0600 secrets file
    assert json.loads(secrets_path.read_text(encoding="utf-8"))["api_key"] == "sk-super-secret"


@pytest.mark.asyncio
async def test_cancel_does_not_persist(tmp_path, monkeypatch):
    config_path, secrets_path = _isolated(tmp_path, monkeypatch)
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        screen = app.screen
        screen.provider_name = "OpenAI"
        screen.model_input.value = "gpt-4o"
        screen.api_input.value = "sk-never-save"
        await pilot.press("escape")
        await pilot.pause()
    assert not config_path.exists(), "cancel must not write config"
    assert not secrets_path.exists(), "cancel must not write secrets"


@pytest.mark.asyncio
async def test_connect_status_never_reveals_key(tmp_path, monkeypatch):
    _isolated(tmp_path, monkeypatch)
    secrets.save_secret("api_key", "sk-hidden-value")
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect status")
        joined = _texts(app)
        assert "set (masked)" in joined
        assert "sk-hidden-value" not in joined


@pytest.mark.asyncio
async def test_save_switches_runtime_and_preserves_session(tmp_path, monkeypatch):
    """Saving through /connect rebuilds the agent on the SAME session."""
    config_path, secrets_path = _isolated(tmp_path, monkeypatch)
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    from kinetic_sdk.conversation.store import JsonFileConversationStore

    store_path = sessions_dir / "s1.json"
    store = JsonFileConversationStore(str(store_path))
    Agent(llm=MockLLMClient([text_response("earlier reply")]), tools=[], state_store=store).run("hello")

    def factory(bridge, *, session_id=None, model=None):
        return Agent(
            llm=MockLLMClient([text_response("after switch")]),
            tools=[],
            state_store=JsonFileConversationStore(str(sessions_dir / "s1.json")),
        )

    app = KineticTuiApp(
        create_agent=factory,
        session_id="s1",
        connection={"model": "gpt-4o", "base_url": "https://api.openai.com/v1"},
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        # initial build resumed the saved conversation
        assert "earlier reply" in _texts(app)
        # open connect, fill a new model, save → rebuild on the same session
        await run_slash(pilot, app, "/connect")
        screen = app.screen
        screen.provider_name = "OpenAI"
        screen.base_url_input.value = "https://api.openai.com/v1"
        screen.model_input.value = "gpt-4o-mini"
        screen.api_input.value = "sk-newly-persisted"
        screen._save()
        await asyncio.sleep(0.1)
        await pilot.pause()
        assert isinstance(app.screen, ChatScreen)
        # session survived the rebuild: the saved history is still rendered
        assert "earlier reply" in _texts(app)
        assert json.loads(config_path.read_text(encoding="utf-8"))["model"] == "gpt-4o-mini"
        assert json.loads(secrets_path.read_text(encoding="utf-8"))["api_key"] == "sk-newly-persisted"
        assert app.session_id == "s1"


def _setup_profile_store(tmp_path, monkeypatch, profiles):
    """Point the CLI secret/config dirs at tmp and seed the profile store."""
    monkeypatch.setattr(secrets, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    from kinetic_sdk.provider.profiles import ProfileStore

    store = ProfileStore(str(tmp_path / "profiles.json"))
    if profiles:
        profiles[0].is_default = True
        store.save(profiles)
        secrets.save_secret("provider.%s.api_key" % profiles[0].name, "sk-stored-key")
    return store


def _mkprofile(name, provider="OpenAI", model="gpt-4o"):
    from kinetic_sdk.provider.profiles import ProviderProfile

    return ProviderProfile(name=name, provider=provider, model=model)


@pytest.mark.asyncio
async def test_connect_profiles_slash_lists_and_uses(tmp_path, monkeypatch):
    _setup_profile_store(tmp_path, monkeypatch, [_mkprofile("default", model="gpt-4o")])
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect profiles")
        joined = _texts(app)
        assert "default" in joined and "OpenAI" in joined and "gpt-4o" in joined
        await run_slash(pilot, app, "/connect use default")
        after = _texts(app)
        assert "activated profile" in after


@pytest.mark.asyncio
async def test_model_auto_routes_with_no_profiles(tmp_path, monkeypatch):
    _setup_profile_store(tmp_path, monkeypatch, [])
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/model auto")
        joined = _texts(app)
        assert "could not choose" in joined


@pytest.mark.asyncio
async def test_model_auto_routes_when_profiles_exist(tmp_path, monkeypatch):
    _setup_profile_store(tmp_path, monkeypatch, [_mkprofile("default", model="gpt-4o"), _mkprofile("deep", "DeepSeek", model="deepseek-chat")])
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/model auto")
        joined = _texts(app)
        assert "routed" in joined


@pytest.mark.asyncio
async def test_discover_button_populates_model_select(tmp_path, monkeypatch):
    from kinetic_sdk.provider.catalog import DiscoveryResult

    models = [
        type("M", (), {"id": "gpt-4o", "display_name": "gpt-4o"})(),
        type("M", (), {"id": "gpt-4o-mini", "display_name": None})(),
    ]
    for m in models:
        m.source = "discovery"
        m.context_window = None
        m.tool_calling = None
        m.input_price_per_mtok = None
        m.output_price_per_mtok = None
        m.vision = None
        m.streaming = None
        m.reasoning = None
        m.updated_at = None

    def _fake(spec, api_key, base_url, **kwargs):
        return DiscoveryResult(models=models)

    monkeypatch.setattr("kinetic_sdk.provider.catalog.discover_models", _fake)
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect")
        screen = app.screen
        screen.provider_name = "OpenAI"
        screen.api_input.value = "sk-key"
        screen._discover()
        await asyncio.sleep(0.3)
        await pilot.pause()
        sel = screen.model_select
        ids = [o[1] for o in sel._options]
        assert "gpt-4o" in ids and "gpt-4o-mini" in ids
        # picking a discovered model fills the model input
        screen.model_select.value = "gpt-4o-mini"
        screen.on_select_changed(type("E", (), {"select": sel, "value": "gpt-4o-mini"})())
        assert screen.model_input.value == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_connect_disconnect_keeps_secret(tmp_path, monkeypatch):
    _isolated(tmp_path, monkeypatch)
    secrets.save_secret("api_key", "sk-keep-me")
    app = KineticTuiApp(_agent())
    async with app.run_test(size=(100, 30)) as pilot:
        await start_chat(pilot, app)
        await run_slash(pilot, app, "/connect disconnect")
        joined = _texts(app)
        assert "disconnected" in joined
    assert secrets.load_secret("api_key") == "sk-keep-me"
