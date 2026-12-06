"""The Kinetic Textual application.

Composition: splash screen → one persistent :class:`ChatScreen`. The app owns
the :class:`AgentBridge` (and therefore the live Agent); everything else in
``tui.widgets`` / ``tui.screens`` is presentation only.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from textual.app import App

from kinetic_sdk.cli.tui.integration.bridge import AgentBridge
from kinetic_sdk.cli.tui.integration.permission import AskRequest
from kinetic_sdk.cli.tui.palette import KineticCommands
from kinetic_sdk.cli.tui.screens import (
    ChatScreen,
    ConfirmScreen,
    QuestionScreen,
    SplashScreen,
)

SPLASH_NAME = "kinetic"


@runtime_checkable
class AgentFactory(Protocol):
    """``(bridge, *, session_id, model) -> Agent`` — the app's only builder."""

    def __call__(
        self,
        bridge: AgentBridge,
        *,
        session_id: str | None = None,
        model: str | None = None,
    ) -> Any: ...


CSS = """
Screen { background: #19161f; color: #e8e6ef; }

#kinetic-header { height: 1; dock: top; background: #241f30; }
#status-bar { height: 1; dock: bottom; background: #241f30; }

#main-layout { layout: horizontal; height: 1fr; width: 100%; }

#sidebar { width: 26; height: 1fr; border-right: solid #352e42; background: #1f1b28; overflow-y: auto; }
#sidebar-title { padding: 0 1; text-style: bold; color: #a78bfa; }
.sidebar-item { padding: 0 1; height: auto; }

#chat-column { width: 1fr; height: 1fr; layout: vertical; }
#chat-view { height: 1fr; width: 100%; padding: 0 1; scrollbar-gutter: stable; }
#composer { height: auto; border-top: solid #352e42; }
#composer-input { height: 4; margin: 1 1; border: round #4a4160; padding: 0 1; }
#composer-hint { height: 1; padding: 0 2; color: #7d7890; }

#splash-title { content-align: center middle; width: 100%; height: 60%; text-style: bold; color: #a78bfa; }
#splash-hint { content-align: center middle; width: 100%; height: auto; color: #7d7890; }

.modal { width: 68; max-width: 92%; height: auto; border: thick #a78bfa; background: #221d2f; padding: 1 2; }
#confirm-title, #question-title { text-style: bold; color: #a78bfa; }
#confirm-input { color: #9fd3a9; }
#confirm-buttons { height: 3; align: center middle; }
#confirm-buttons Button { margin: 0 1; }
#question-input { margin: 1 0; }

#connect-card { width: 70; max-width: 94%; height: auto; border: thick #a78bfa; background: #221d2f; padding: 0 2; }
#connect-title { text-style: bold; color: #a78bfa; padding-top: 1; }
#connect-subtitle { color: #8d88a0; }
.field-label { text-style: bold; color: #a78bfa; margin-top: 1; }
#connect-provider { margin-top: 0; }
#api-row { height: auto; }
#api-row #connect-api-key { width: 1fr; }
#connect-toggle { width: 10; margin-left: 1; }
#connect-base-url, #connect-model { margin-top: 0; }
#connect-status { margin-top: 0; }
#connect-buttons { height: auto; align: center middle; margin-top: 1; margin-bottom: 1; }
#connect-buttons Button { margin: 0 1; }

/* Responsive layout is handled in ChatScreen.on_resize (width thresholds) so
   the behaviour is deterministic and testable without @media query support. */
"""


class KineticTuiApp(App[None]):
    """The KINETIC interactive chat application."""

    TITLE = SPLASH_NAME
    SUB_TITLE = "AI coding agent"

    # Ctrl+P opens Textual's built-in palette populated by our provider
    # (kinetic commands/models/sessions/tools — see tui/palette.py).
    COMMANDS = {KineticCommands}

    def __init__(
        self,
        agent: Any = None,
        *,
        create_agent: AgentFactory | None = None,
        session_id: str | None = None,
        plan_mode: bool = False,
        connection: dict[str, Any] | None = None,
        trace_path: str | None = None,
    ) -> None:
        super().__init__()
        self.session_id = session_id or "default"
        self.plan_mode = plan_mode
        from kinetic_sdk.observability.execution_trace import TraceStore

        self.trace_store = TraceStore(trace_path) if trace_path else TraceStore()
        self._trace: Any | None = None
        #: Live provider connection (model / api_key / base_url). Read by the
        #: agent factory on every (re)build; updated by ``/connect``.
        self.connection: dict[str, Any] = dict(connection or {})
        self._provider_manager: Any | None = None
        self.bridge = AgentBridge(self)

        self._factory: AgentFactory
        if create_agent is None:

            def _fixed(
                bridge: AgentBridge,
                *,
                session_id: str | None = None,
                model: str | None = None,
            ) -> Any:
                return agent

            self._factory = _fixed
        else:
            self._factory = create_agent

        self.agent = self.build_agent()
        self.bridge.attach(self.agent)
        self.chat_screen = ChatScreen(self)

    # --- agent construction -----------------------------------------------

    def build_agent(
        self, *, session_id: str | None = None, model: str | None = None
    ) -> Any:
        """Build (or rebuild) the live agent through the injected factory."""
        agent = self._factory(self.bridge, session_id=session_id or self.session_id, model=model)
        self._attach_trace(agent)
        return agent

    def _attach_trace(self, agent: Any) -> None:
        """Attach an execution-trace recorder to the agent's public bus."""
        from kinetic_sdk.observability.execution_trace import ExecutionTrace

        if self._trace is not None:
            self._trace.detach()
        self._trace = ExecutionTrace(agent.event_bus)

    def agent_config_provider(self) -> str:
        """The provider name recorded in config (``/connect`` prefill)."""
        from kinetic_sdk.cli import main as cli_main

        return str(cli_main.get_config("provider", ""))

    def switch_connection(
        self, model: str, base_url: str | None = None, api_key: str | None = None
    ) -> None:
        """Update the live connection and rebuild the agent (session preserved).

        ``api_key=None`` keeps whatever the key store/env provides; pass ``""``
        to explicitly disconnect (mock fallback).
        """
        self.connection["model"] = model
        self.connection["base_url"] = base_url or ""
        if api_key is not None:
            self.connection["api_key"] = api_key
        self.chat_screen.rebuild_agent(model=model)

    # --- provider setup ---------------------------------------------------

    def open_connect(self) -> None:
        """Push the ``/connect`` provider-setup modal (UI thread)."""
        from kinetic_sdk.cli.tui.connect_screen import ConnectScreen

        self.push_screen(ConnectScreen(self))

    def open_palette(self) -> None:
        """Open the command palette (Ctrl+P / ``/palette``)."""
        self.action_command_palette()

    def provider_manager(self) -> Any:
        """Build (and cache) the ProviderManager over the CLI profile store."""
        if getattr(self, "_provider_manager", None) is not None:
            return self._provider_manager
        from kinetic_sdk.cli import secrets
        from kinetic_sdk.provider import ProfileStore, ProviderManager

        store = ProfileStore(secrets.CONFIG_DIR / "profiles.json")
        registry = None
        try:
            from kinetic_sdk.secret import DictSecretProvider, SecretRegistry

            keys = secrets.load_secrets()
            registry = SecretRegistry([DictSecretProvider(keys)]) if keys else None
        except Exception:  # noqa: BLE001 - secret layer is best-effort
            registry = None
        self._provider_manager = ProviderManager(store, secrets=registry)
        return self._provider_manager

    def activate_profile(self, name: str) -> bool:
        """Activate a saved provider profile and rebuild the agent."""
        manager = self.provider_manager()
        try:
            profile = manager.profiles.get(name)
        except KeyError:
            self.chat_screen.show_error(f"unknown profile {name!r}")
            return False
        key = manager.resolve_api_key(profile)
        self.switch_connection(profile.model, profile.api_base or "", key)
        self.chat_screen.show_system(f"activated profile {name!r} ({profile.provider} · {profile.model})")
        return True

    def route_task(self, task: str) -> Any:
        """Pick a model via the router and switch to it (AUTO routing)."""
        from kinetic_sdk.routing import ModelRouter, RoutingMode
        from kinetic_sdk.routing.router import Candidate

        manager = self.provider_manager()
        profiles = manager.profiles.all()
        if not profiles:
            self.chat_screen.show_error("routing could not choose a model — configure a provider profile first")
            return None
        candidates = [Candidate(p) for p in profiles]
        router = ModelRouter(candidates, mode=RoutingMode.AUTO)
        decision = router.select(task)
        if decision.needs_confirmation or decision.profile is None:
            self.chat_screen.show_error("routing could not choose a model — pick one manually")
            return None
        profile = decision.profile
        key = manager.resolve_api_key(profile)
        self.switch_connection(profile.model, profile.api_base or "", key)
        self.chat_screen.show_system(
            f"routed ({decision.mode.value}) → {profile.provider} · {profile.model}"
        )
        return decision

    def disconnect_connection(self) -> None:
        """Drop the active API key (force mock); the saved secret is kept."""
        self.connection["api_key"] = ""
        self.chat_screen.rebuild_agent(model=self.connection.get("model"))
        self.chat_screen.show_system("disconnected — using the mock LLM. Saved API key retained.")

    # --- screen navigation ------------------------------------------------

    def on_mount(self) -> None:
        self.push_screen(SplashScreen())

    def switch_to_chat(self) -> None:
        self.switch_screen(self.chat_screen)

    # --- bridge callbacks (UI thread) -------------------------------------

    def on_run_started(self) -> None:
        self.chat_screen.ui_run_started()

    def on_agent_idle(self, error: str | None = None) -> None:
        self.chat_screen.ui_idle(error=error)
        if self._trace is not None and self._trace.record.started_at:
            self.trace_store.add(self._trace.record)

    def on_classified(self, payload: dict[str, Any]) -> None:
        self.chat_screen.ui_classified(payload)

    def on_escalated(self, payload: dict[str, Any]) -> None:
        self.chat_screen.ui_escalated(payload)

    def on_usage(self, usage: dict[str, Any]) -> None:
        self.chat_screen.ui_usage(usage)

    def on_compacted(self, payload: dict[str, Any]) -> None:
        self.chat_screen.ui_compacted(payload)

    def on_cancelled(self, payload: dict[str, Any]) -> None:
        self.chat_screen.ui_cancelled(payload)

    # --- interaction modals ------------------------------------------------

    def show_confirmation(self, request: Any) -> None:
        """Push the Approve/Reject modal (UI thread, one per request)."""
        self.push_screen(ConfirmScreen(request))

    def show_question(self, request: Any) -> None:
        """Push the ask-user modal (UI thread)."""
        self.push_screen(QuestionScreen(request))

    def ask_user(self, question: str) -> str:
        """Blocking AskUserTool handler — runs on the Agent thread."""
        request = AskRequest(question)
        try:
            self.call_from_thread(self.show_question, request)
        except Exception:
            return ""
        return request.wait()