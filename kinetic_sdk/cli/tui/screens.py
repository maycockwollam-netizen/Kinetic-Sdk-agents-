"""Screens: splash, the main chat screen and the interaction modals.

The chat screen composes the header, a (collapsible) session sidebar, the
conversation flow, the composer and the status bar. Permission and ask-user
prompts are pushed as modal screens whose verdicts are relayed back to the
blocked Agent thread (see :mod:`kinetic_sdk.cli.tui.integration.permission`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Input, Static

from kinetic_sdk.cli.tui import slash
from kinetic_sdk.cli.tui.integration.session import render_state
from kinetic_sdk.cli.tui.widgets.chat_view import ChatView
from kinetic_sdk.cli.tui.widgets.composer import Composer
from kinetic_sdk.cli.tui.widgets.header import IDLE, RUNNING, KineticHeader
from kinetic_sdk.cli.tui.widgets.status_bar import StatusBar

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a runtime cycle
    from kinetic_sdk.cli.tui.app import KineticTuiApp

SPLASH_NAME = "kinetic"


class SplashScreen(Screen[None]):
    """Startup title screen; Enter or a short timer goes to the chat."""

    BINDINGS = [("enter,space", "go_chat", "Start")]

    def compose(self) -> ComposeResult:
        yield Static(SPLASH_NAME.upper(), id="splash-title")
        yield Static("AI coding agent — press Enter to start", id="splash-hint")

    def on_mount(self) -> None:
        self.set_timer(1.4, self.action_go_chat)

    def action_go_chat(self) -> None:
        app: Any = self.app
        app.switch_to_chat()


class ConfirmScreen(Screen[None]):
    """Approve / Reject a permission prompt (relays the human verdict)."""

    BINDINGS = [
        ("y", "approve", "Approve"),
        ("n", "reject", "Reject"),
        ("escape", "reject", "Reject"),
    ]

    def __init__(self, request: Any) -> None:
        super().__init__()
        self.request = request

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static("Permission required", id="confirm-title"),
            Static(self.request.tool_name, id="confirm-tool"),
            Static(self.request.text, id="confirm-input"),
            Horizontal(
                Button("Approve (y)", variant="success", id="approve"),
                Button("Reject (n)", variant="error", id="reject"),
                id="confirm-buttons",
            ),
            id="confirm-modal",
            classes="modal",
        )

    def action_approve(self) -> None:
        self.request.approve()
        self.app.pop_screen()

    def action_reject(self) -> None:
        self.request.reject()
        self.app.pop_screen()

    def on_button_pressed(self, event: Any) -> None:
        if event.button.id == "approve":
            self.action_approve()
        elif event.button.id == "reject":
            self.action_reject()


class QuestionScreen(Screen[None]):
    """Text-input modal backing ``AskUserTool``."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, request: Any) -> None:
        super().__init__()
        self.request = request

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static("ask_user", id="question-title"),
            Static(self.request.question, id="question-text"),
            Input(placeholder="your answer…", id="question-input"),
            id="question-modal",
            classes="modal",
        )

    def on_mount(self) -> None:
        self.query_one("#question-input", Input).focus()

    def on_input_submitted(self, event: Any) -> None:
        self.request.set_answer(event.value)
        self.app.pop_screen()

    def action_cancel(self) -> None:
        self.request.set_answer("")
        self.app.pop_screen()


class ChatScreen(Screen[None]):
    """The main single-column conversation screen."""

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+c", "cancel", "Cancel"),
        ("escape", "cancel", "Cancel"),
        ("f2", "toggle_sidebar", "Toggle sidebar"),
        ("ctrl+n", "focus_composer", "Focus input"),
    ]

    def __init__(self, app: "KineticTuiApp") -> None:
        super().__init__()
        self._kinetic_app = app
        self._chat_view: ChatView | None = None
        #: Responsive state. On narrow terminals the sidebar is always hidden;
        #: on wide terminals F2 toggles it.
        self._sidebar_hidden = False

    @property
    def kinetic_app(self) -> "KineticTuiApp":
        """The owning :class:`~kinetic_sdk.cli.tui.app.KineticTuiApp`."""
        return self._kinetic_app

    @property
    def chat_view(self) -> ChatView:
        """The conversation flow (resolved lazily) for slash/test access."""
        return self._chat_view or self.query_one("#chat-view", ChatView)

    # --- compose ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield KineticHeader(id="kinetic-header")
        yield Horizontal(
            VerticalScroll(Static("sessions", id="sidebar-title"), id="sidebar"),
            Vertical(
                ChatView(id="chat-view"),
                Composer(
                    on_submit=self._on_submit,
                    on_cancel=self._on_cancel,
                    id="composer",
                ),
                id="chat-column",
            ),
            id="main-layout",
        )
        yield StatusBar(id="status-bar")

    def on_mount(self) -> None:
        self._chat_view = self.query_one("#chat-view", ChatView)
        self.kinetic_app.bridge.chat_view = self._chat_view
        header = self.query_one("#kinetic-header", KineticHeader)
        header.set_session(self.kinetic_app.session_id)
        header.set_model(str(getattr(self.kinetic_app.agent.llm, "model", "?")))
        self._refresh_sidebar()
        self._render_history()
        self._refresh_status_bar()
        self.query_one(Composer).input_field.focus()

    # --- submit / slash ---------------------------------------------------

    def _on_submit(self, text: str) -> None:
        if self.kinetic_app.bridge.is_running:
            return
        if text.startswith("/"):
            slash.run_slash(self, text)
            return
        self.run_text(text)

    def _on_cancel(self) -> None:
        self.kinetic_app.bridge.cancel()

    def action_cancel(self) -> None:
        self.kinetic_app.bridge.cancel()

    def run_text(self, text: str) -> None:
        view = self.chat_view
        view.add_user(text)
        assistant = view.open_assistant()
        self.kinetic_app.bridge.start(text, assistant)

    # --- slash-command backends ------------------------------------------

    def show_system(self, text: str) -> None:
        self.chat_view.add_system(text)

    def show_error(self, text: str) -> None:
        self.chat_view.add_system(f"error: {text}")

    def show_markdown(self, text: str) -> None:
        self.chat_view.add_assistant(text)

    def list_sessions(self) -> list[Any]:
        from kinetic_sdk.conversation.sessions import SessionStore

        directory = Path.cwd() / ".kinetic" / "sessions"
        try:
            return SessionStore(str(directory)).list()
        except Exception:
            return []

    def rebuild_agent(self, *, session_id: str | None = None, model: str | None = None) -> None:
        if self.kinetic_app.bridge.is_running:
            self.show_system("still running — cancel it first")
            return
        app = self.kinetic_app
        app.session_id = session_id if session_id is not None else app.session_id
        agent = app.build_agent(session_id=app.session_id, model=model)
        app.bridge.rebind(agent)
        app.agent = agent
        self._render_history()
        self._refresh_sidebar()
        header = self.query_one("#kinetic-header", KineticHeader)
        header.set_session(app.session_id)
        header.set_model(str(getattr(agent.llm, "model", "?")))
        header.set_status(IDLE)

    def reset_conversation(self) -> None:
        self.rebuild_agent()
        self.chat_view.clear()
        self._render_history()
        self.show_system("conversation reset")

    def set_model(self, model: str) -> None:
        self.rebuild_agent(model=model)
        self.show_system(f"switched to model {model}")

    def switch_session(self, session_id: str) -> None:
        from kinetic_sdk.conversation.sessions import SessionStore

        directory = Path.cwd() / ".kinetic" / "sessions"
        try:
            SessionStore(str(directory))._validate_id(session_id)
        except ValueError as exc:
            self.show_error(str(exc))
            return
        self.rebuild_agent(session_id=session_id)
        self.show_system(f"session switched → {session_id}")

    def force_compact(self) -> None:
        agent = self.kinetic_app.agent
        manager = agent.context_manager
        new_state = manager.compact(agent.state)
        if new_state is agent.state:
            self.show_system("context compacted: nothing to elide")
        else:
            agent.state = new_state
            self.show_system("context compacted")

    # --- /connect ----------------------------------------------------------

    def open_connect(self) -> None:
        """Open the provider-setup modal (via the app, UI thread)."""
        self.kinetic_app.open_connect()

    def show_connect_status(self) -> None:
        """Report the current provider/model without revealing the key."""
        from kinetic_sdk.cli import main as cli_main
        from kinetic_sdk.cli import secrets
        from kinetic_sdk.cli.tui.connect_screen import infer_provider

        model = str(cli_main.get_config("model", ""))
        base = str(cli_main.get_config("base_url", ""))
        provider = str(cli_main.get_config("provider", ""))
        if not provider:
            provider = infer_provider(model, base)
        active = str(self.kinetic_app.connection.get("model", model) or "")
        key_state = "set (masked)" if secrets.keys_have_secret("api_key") else "not stored"
        self.show_markdown(
            f"**provider:** {provider or '(none)'}\n\n"
            f"**active model:** {active or '(none)'}\n\n"
            f"**base url:** {base or '(provider default)'}\n\n"
            f"**api key:** {key_state}"
        )

    # --- UI callbacks (called by the bridge on the UI thread) -------------

    def ui_run_started(self) -> None:
        self.query_one("#kinetic-header", KineticHeader).set_status(RUNNING)
        self.query_one(Composer).set_running(True)
        self._refresh_status_bar()

    def ui_idle(self, error: str | None = None) -> None:
        self.query_one("#kinetic-header", KineticHeader).set_status(IDLE)
        self.query_one(Composer).set_running(False)
        if error:
            self.show_error(error)
        self._refresh_status_bar()

    def ui_classified(self, payload: dict[str, Any]) -> None:
        mode = str(payload.get("applied_mode") or payload.get("mode") or "")
        if mode:
            self.query_one("#kinetic-header", KineticHeader).set_mode(mode)
        self._refresh_status_bar()

    def ui_escalated(self, payload: dict[str, Any]) -> None:
        to_mode = str(payload.get("to") or "")
        if to_mode:
            self.query_one("#kinetic-header", KineticHeader).set_mode(to_mode)
        self.show_system(f"escalated {payload.get('from')} → {to_mode}")

    def ui_usage(self, usage: dict[str, Any]) -> None:
        bar = self.query_one("#status-bar", StatusBar)
        bar.set_tokens(usage.get("input_tokens"), usage.get("output_tokens"))
        bar.set_cost(usage.get("cost_usd"))

    def ui_compacted(self, payload: dict[str, Any]) -> None:
        before = payload.get("messages_before")
        after = payload.get("messages_after")
        if before is not None and after is not None:
            self.show_system(f"context compacted ({before} → {after} messages)")
        else:
            self.show_system("context compacted")

    def ui_cancelled(self, _payload: dict[str, Any]) -> None:
        self.show_system("run cancelled")

    # --- status / sidebar ------------------------------------------------

    def _render_history(self) -> None:
        render_state(self.chat_view, self.kinetic_app.agent.state)

    def _refresh_status_bar(self) -> None:
        bar = self.query_one("#status-bar", StatusBar)
        agent = self.kinetic_app.agent
        bar.set_workspace(str(Path.cwd()))
        model = str(getattr(agent.llm, "model", ""))
        bar.set_model(model)
        try:
            ctx_used = agent.context_manager.estimate_state_tokens(agent.state)
            bar.set_context(ctx_used, agent.model_context_limit)
        except Exception:
            bar.set_context(None, None)
        snapshot = agent.usage.snapshot()
        bar.set_tokens(snapshot.input_tokens, snapshot.output_tokens)
        bar.set_cost(snapshot.cost_usd)
        bar.set_session(self.kinetic_app.session_id)

    def _refresh_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar", VerticalScroll)
        sidebar.remove_children()
        from kinetic_sdk.cli.tui.widgets.sidebar import SessionItem

        sessions = self.list_sessions()[:12]
        if not sessions:
            sidebar.mount(Static("no sessions yet", classes="sidebar-item"))
            return
        for info in sessions:
            item = SessionItem(info, self.kinetic_app.session_id)
            item._on_activate = lambda session_id: self.switch_session(session_id)
            sidebar.mount(item)

    # --- keys -------------------------------------------------------------

    def action_toggle_sidebar(self) -> None:
        self._sidebar_hidden = not self._sidebar_hidden
        self._apply_responsive()
        self.query_one(Composer).input_field.focus()

    def action_focus_composer(self) -> None:
        self.query_one(Composer).input_field.focus()

    def action_quit(self) -> None:
        self.app.exit()

    # --- responsive layout -------------------------------------------------

    def on_resize(self, event: Any) -> None:
        """Hide the sidebar on narrow terminals; keep it usable on wide ones."""
        self._apply_responsive()

    @property
    def narrow(self) -> bool:
        """Terminals narrower than 80 columns get a one-column layout."""
        return self.size.width < 80

    def _apply_responsive(self) -> None:
        sidebar = self.query_one("#sidebar", VerticalScroll)
        if self.narrow:
            sidebar.styles.display = "none"
        else:
            sidebar.styles.display = "none" if self._sidebar_hidden else "block"
        self._refresh_sidebar()

    def refresh_sidebar(self) -> None:
        self._refresh_sidebar()

    def refresh_status_bar(self) -> None:
        self._refresh_status_bar()