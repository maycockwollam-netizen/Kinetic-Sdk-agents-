"""``/connect`` — the provider-setup modal.

A Textual :class:`~textual.screen.Screen` that lets the user pick a provider,
enter an API key (masked, with show/hide), set a base URL and model, run a
real connection test and save. Saving persists credentials to the CLI secret
store and the non-secret bits to ``config.json``, then rebuilds the running
agent without touching the conversation or the permission policy.

Security invariants enforced here:

* The API key field is ``password``-masked and never put on the event bus,
  into conversation state, into command history or into exception messages.
* The key is only written to disk by :func:`~kinetic_sdk.cli.secrets.save_secret`
  (user-only ``0600`` file), never into ``config.json``.
* Cancel discards the in-memory form (nothing is persisted).
"""

from __future__ import annotations

import threading
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Input, Select, Static

from kinetic_sdk.cli import secrets
from kinetic_sdk.cli.tui.provider import (
    PROVIDERS,
    ProviderInfo,
    provider_by_name,
    test_connection,
)

GREEN = "#4ade80"
RED = "#f87171"
YELLOW = "#fbbf24"


def infer_provider(model: str, base_url: str) -> str:
    """Best-effort current provider from the saved connection strings."""
    model = (model or "").lower()
    base_url = (base_url or "").lower()
    for prefix, name in (
        ("anthropic/", "Anthropic"),
        ("gemini/", "Google Gemini"),
        ("deepseek/", "DeepSeek"),
        ("openrouter/", "OpenRouter"),
    ):
        if model.startswith(prefix):
            return name
    for name, needles in (
        ("Gemini", ("gemini",)),
        ("Anthropic", ("claude",)),
        ("DeepSeek", ("deepseek",)),
        ("OpenRouter", ("openrouter",)),
    ):
        if any(needle in model for needle in needles):
            return name
    for needle, name in (
        ("openrouter", "OpenRouter"),
        ("deepseek", "DeepSeek"),
        ("generativelanguage", "Google Gemini"),
        ("anthropic", "Anthropic"),
        ("api.openai.com", "OpenAI"),
    ):
        if needle in base_url:
            return name
    return "OpenAI"


def validate_connection(provider: ProviderInfo, api_key: str, base_url: str, model: str) -> str | None:
    """Return an error message, or ``None`` when the form is valid."""
    base_url = (base_url or "").strip()
    model = (model or "").strip()
    if provider.name == "Custom OpenAI-compatible":
        if not base_url:
            return "Base URL is required for a custom provider"
        if not model:
            return "Model is required for a custom provider"
    elif not model:
        return "Model is required"
    return None


class StatusDot(Static):
    """Small status line with a coloured dot."""


class ConnectScreen(Screen[None]):
    """Provider setup: credentials, connection test and save."""

    BINDINGS = [
        ("tab", "focus_next", "Next"),
        ("shift+tab", "focus_previous", "Previous"),
        ("escape", "cancel", "Cancel"),
        ("ctrl+s", "save", "Save"),
    ]

    def __init__(self, app: Any) -> None:
        super().__init__()
        self.app_ref = app
        conn = app.connection
        current_provider = str(app.agent_config_provider())
        self.provider_name = current_provider or infer_provider(
            conn.get("model", ""), conn.get("base_url", "")
        )
        self._testing = False

    # --- compose ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        options = [(p.name, p.name) for p in PROVIDERS]
        selected = self.provider_name if any(p == self.provider_name for _, p in options) else "OpenAI"

        self.provider_select = Select(options, value=selected, id="connect-provider", prompt="Provider")
        self.api_input = Input(
            placeholder="sk-…",
            password=True,
            id="connect-api-key",
        )
        self.toggle_button = Button("Show", id="connect-toggle", classes="small")
        self.base_url_input = Input(id="connect-base-url", placeholder="https://api.openai.com/v1")
        self.model_input = Input(id="connect-model", placeholder="gpt-4o-mini")
        self.discover_button = Button("Discover Models", id="connect-discover")
        self.model_select: Select = Select([], id="connect-model-select", allow_blank=True)
        self.status = StatusDot("○ Not tested", id="connect-status")

        conn = self.app_ref.connection
        if conn.get("base_url"):
            self.base_url_input.value = str(conn["base_url"])
        if conn.get("model"):
            self.model_input.value = str(conn["model"]).removeprefix(self._prefix())
        stored_key = secrets.load_secret("api_key")
        if stored_key:
            self.api_input.value = stored_key

        yield VerticalScroll(
            Static("CONNECT A MODEL PROVIDER", id="connect-title"),
            Static("Configure credentials and select your AI model.", id="connect-subtitle"),
            Static("Provider", classes="field-label"),
            self.provider_select,
            Static("API KEY", classes="field-label"),
            Horizontal(self.api_input, self.toggle_button, id="api-row"),
            Static("BASE URL", classes="field-label"),
            self.base_url_input,
            Static("MODEL", classes="field-label"),
            self.model_input,
            Horizontal(self.discover_button, id="discover-row"),
            self.model_select,
            Static("CONNECTION STATUS", classes="field-label"),
            self.status,
            Horizontal(
                Button("Test Connection", id="connect-test", variant="primary"),
                Button("Save", id="connect-save", variant="success"),
                Button("Cancel", id="connect-cancel", variant="error"),
                id="connect-buttons",
            ),
            id="connect-card",
        )

    def _prefix(self) -> str:
        provider = provider_by_name(self.provider_name)
        return provider.model_prefix if provider is not None else ""

    # --- events -----------------------------------------------------------

    def on_mount(self) -> None:
        self._sync_fields_from_provider(overwrite=False)
        self.query_one("#connect-api-key", Input).focus()

    def on_select_changed(self, event: Any) -> None:
        if event.select is self.provider_select:
            self.provider_name = str(event.value)
            self._sync_fields_from_provider(overwrite=True)
            self.model_select.set_options([])
        elif event.select is self.model_select:
            self.model_input.value = str(event.value)

    def on_button_pressed(self, event: Any) -> None:
        button = event.button
        if button.id == "connect-test":
            self._test_connection()
        elif button.id == "connect-save":
            self._save()
        elif button.id == "connect-cancel":
            self._cancel()
        elif button.id == "connect-toggle":
            self._toggle_key()
        elif button.id == "connect-discover":
            self._discover()

    # --- helpers ----------------------------------------------------------

    def _sync_fields_from_provider(self, overwrite: bool) -> None:
        provider = provider_by_name(self.provider_name)
        if provider is None:
            return
        base_url = self.base_url_input.value
        model = self.model_input.value
        if overwrite or not base_url:
            self.base_url_input.value = provider.default_base_url
        if overwrite or not model:
            self.model_input.value = provider.default_model

    def _current(self) -> tuple[ProviderInfo, str, str, str]:
        provider = provider_by_name(self.provider_name) or provider_by_name("OpenAI")
        api_key = self.api_input.value.strip()
        base_url = self.base_url_input.value.strip()
        model = self.model_input.value.strip()
        assert provider is not None
        return provider, api_key, base_url, model

    def _set_status(self, text: str, style: str | None = None) -> None:
        from rich.text import Text

        self.status.update(Text(text, style=style) if style else text)

    def _toggle_key(self) -> None:
        self.api_input.password = not self.api_input.password
        self.toggle_button.label = "Hide" if not self.api_input.password else "Show"

    # --- actions ----------------------------------------------------------

    def _cancel(self) -> None:
        self.app.pop_screen()

    def _test_connection(self) -> None:
        if self._testing:
            return
        provider, api_key, base_url, model = self._current()
        error = validate_connection(provider, api_key, base_url, model)
        if error:
            self._set_status(f"● {error}", style=f"bold {RED}")
            return
        self._testing = True
        self.query_one("#connect-test", Button).disabled = True
        self._set_status("◉ Testing…", style=f"bold {YELLOW}")
        threading.Thread(target=self._run_test, args=(provider, api_key, base_url, model), daemon=True).start()

    def _run_test(self, provider: ProviderInfo, api_key: str, base_url: str, model: str) -> None:
        result = test_connection(provider, api_key, base_url, model)
        self.app.call_from_thread(self._finish_test, result)

    def _finish_test(self, result: Any) -> None:
        self._testing = False
        self.query_one("#connect-test", Button).disabled = False
        marker = "●" if result.ok else "●"
        style = GREEN if result.ok else RED
        self._set_status(f"{marker} {result.status} — {result.message}", style=f"bold {style}")

    def _discover(self) -> None:
        """Discover models for the current provider/key via the SDK catalog."""
        provider, api_key, base_url, _ = self._current()
        from kinetic_sdk.provider.catalog import provider_spec

        spec = provider_spec(provider.name)
        if spec is None:
            self._set_status("● unsupported provider", style=f"bold {RED}")
            return
        if not api_key:
            self._set_status("● API key is required to discover models", style=f"bold {RED}")
            return
        self.discover_button.disabled = True
        self._set_status("◉ Discovering models…", style=f"bold {YELLOW}")
        threading.Thread(
            target=self._run_discover, args=(spec, api_key, base_url), daemon=True
        ).start()

    def _run_discover(self, spec: Any, api_key: str, base_url: str) -> None:
        from kinetic_sdk.provider.catalog import discover_models

        result = discover_models(spec, api_key, base_url or spec.default_base_url)
        self.app.call_from_thread(self._finish_discover, result)

    def _finish_discover(self, result: Any) -> None:
        self.discover_button.disabled = False
        if result.error or not result.models:
            self._set_status(f"● discovery failed — {result.error or 'no models'}", style=f"bold {RED}")
            return
        options = [(m.display_name or m.id, m.id) for m in result.models]
        self.model_select.set_options(options)
        self._set_status(f"● {len(result.models)} models discovered — pick one or type manually")

    def _save(self) -> None:
        provider, api_key, base_url, model = self._current()
        error = validate_connection(provider, api_key, base_url, model)
        if error:
            self._set_status(f"● {error}", style=f"bold {RED}")
            return
        model_string = model
        if provider.model_prefix:
            model_string = f"{provider.model_prefix}{model}"
        from kinetic_sdk.cli import main as cli_main

        old_model = str(cli_main.get_config("model", ""))
        old_base = str(cli_main.get_config("base_url", ""))
        old_provider = str(cli_main.get_config("provider", ""))
        old_key = secrets.load_secret("api_key")
        try:
            if api_key:
                secrets.save_secret("api_key", api_key)
            cli_main.save_config("model", model_string)
            cli_main.save_config("base_url", base_url)
            cli_main.save_config("provider", provider.name)
            self.app_ref.switch_connection(model_string, base_url, api_key or None)
        except Exception as exc:  # noqa: BLE001 - roll back and surface
            # Restore previous persisted values (key untouched on failure).
            if old_key is not None:
                secrets.save_secret("api_key", old_key)
            if old_model:
                cli_main.save_config("model", old_model)
            else:
                cli_main.delete_config("model")
            if old_base:
                cli_main.save_config("base_url", old_base)
            else:
                cli_main.delete_config("base_url")
            if old_provider:
                cli_main.save_config("provider", old_provider)
            else:
                cli_main.delete_config("provider")
            self._set_status(f"● Save failed — {str(exc)[:120]}", style=f"bold {RED}")
            return
        # The connection was updated in-memory on success.
        self.app.pop_screen()
        self.app_ref.notify(
            f"Connected: {provider.name} · {model_string}",
            title="Provider setup",
            severity="information" if not api_key else "information",
        )

    # --- key bindings ----------------------------------------------------

    def action_focus_next(self) -> None:
        self.focus_next()

    def action_focus_previous(self) -> None:
        self.focus_previous()

    def action_cancel(self) -> None:
        self._cancel()

    def action_save(self) -> None:
        self._save()