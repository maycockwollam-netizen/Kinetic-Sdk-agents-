"""AgentBridge — runs the Agent and routes its events into the TUI.

The bridge is the only place the TUI talks to a live :class:`Agent`. It:

* runs ``agent.run(text, stream=True)`` on a daemon worker thread,
* subscribes to the agent's public :class:`~kinetic_sdk.event.bus.EventBus`
  (``"*"``) and marshals every event to the Textual UI thread via
  ``app.call_from_thread``, and
* wires the two hooks ``build_agent`` consumes: ``capture_input_hook``
  (BEFORE_TOOL_CALL — records tool input for display) and
  ``confirmation_hook`` (ON_PERMISSION_CHECK — the confirm modal).

The bridge never executes a tool itself. The Agent loop is the only executor,
so a UI refresh can never double-run a tool. Tool blocks are display-only
widgets keyed by the event's ``call_id``.
"""

from __future__ import annotations

import threading
from typing import Any

from kinetic_sdk.cli.tui.integration.permission import PermissionGate
from kinetic_sdk.cli.tui.widgets.tool_widget import ToolCallWidget, ToolState
from kinetic_sdk.hooks import HookContext, HookResult


class AgentBridge:
    """Bound to one :class:`Agent`; forwards its events into the app."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.agent: Any | None = None
        self.chat_view: Any | None = None
        self.gate = PermissionGate(app)
        self._running = False
        self._subscribed = False
        self._tools: dict[str, ToolCallWidget] = {}
        self.current_assistant: Any | None = None

    # --- wiring -----------------------------------------------------------

    def attach(self, agent: Any) -> None:
        """Bind the bridge to *agent* (subscribe + register hooks)."""
        if self.agent is not None and self._subscribed and self.agent is not agent:
            self.detach(self.agent)
        self.agent = agent
        if self._subscribed:
            return
        bus = getattr(agent, "event_bus", None)
        if bus is not None:
            bus.subscribe("*", self._dispatch)
        hooks = getattr(agent, "hooks", None)
        if hooks is not None:
            from kinetic_sdk.hooks import HookPoint

            if not hooks.hooks_for(HookPoint.BEFORE_TOOL_CALL):
                hooks.register(HookPoint.BEFORE_TOOL_CALL, self.capture_input_hook)
            if not hooks.hooks_for(HookPoint.ON_PERMISSION_CHECK):
                hooks.register(HookPoint.ON_PERMISSION_CHECK, self.confirmation_hook)
        self._subscribed = True

    def rebind(self, agent: Any) -> None:
        """Rebind to a freshly built agent (model/session switch)."""
        self.detach(self.agent)
        self._subscribed = False
        self.attach(agent)

    def detach(self, agent: Any) -> None:
        """Unsubscribe from *agent* (stops receiving its events)."""
        if agent is None:
            return
        bus = getattr(agent, "event_bus", None)
        if bus is not None:
            try:
                bus.unsubscribe("*", self._dispatch)
            except (KeyError, ValueError):
                pass
        hooks = getattr(agent, "hooks", None)
        if hooks is not None:
            from kinetic_sdk.hooks import HookPoint

            for point in (HookPoint.BEFORE_TOOL_CALL, HookPoint.ON_PERMISSION_CHECK):
                try:
                    hooks.unregister(point, self.capture_input_hook)
                except (KeyError, ValueError):
                    pass
                try:
                    hooks.unregister(point, self.confirmation_hook)
                except (KeyError, ValueError):
                    pass

    # --- hooks consumed by build_agent -----------------------------------

    def capture_input_hook(self, context: HookContext) -> HookResult | None:
        """BEFORE_TOOL_CALL — surface the tool input in the running widget."""
        app = self.app
        if app is not None:
            try:
                app.call_from_thread(
                    self._capture_input, context.tool_name, context.tool_input
                )
            except Exception:
                pass
        return None

    def confirmation_hook(self, context: HookContext) -> HookResult | None:
        return self.gate.hook(context)

    # --- running ----------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, text: str, assistant: Any) -> bool:
        """Kick off a run on a worker thread. No-op while already running."""
        if self._running or self.agent is None:
            return False
        self._running = True
        self._tools = {}
        self.current_assistant = assistant
        threading.Thread(target=self._worker, args=(text,), daemon=True).start()
        return True

    def cancel(self) -> None:
        self.gate.cancel_pending()
        if self.agent is not None:
            self.agent.cancel()

    def _worker(self, text: str) -> None:
        agent = self.agent
        if agent is None:
            return
        try:
            result = agent.run(text, stream=True)
            self.app.call_from_thread(self._on_worker_done, result, None)
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI
            self.app.call_from_thread(self._on_worker_done, None, str(exc))

    def _on_worker_done(self, result: str | None, error: str | None) -> None:
        for widget in self._tools.values():
            if widget.state in (ToolState.PENDING, ToolState.RUNNING):
                widget.set_cancelled()
        self._tools = {}
        self.current_assistant = None
        self._running = False
        self.app.on_agent_idle(error=error)

    # --- event dispatch ---------------------------------------------------

    def _dispatch(self, event: Any) -> None:
        try:
            self.app.call_from_thread(self._handle, event)
        except Exception:
            pass

    def _handle(self, event: Any) -> None:
        handler = getattr(self, f"_event_{event.type.replace('.', '_')}", None)
        if handler is not None:
            handler(event)

    def _capture_input(self, tool_name: str | None, tool_input: Any) -> None:
        if not self._running or tool_name is None:
            return
        for cid, widget in reversed(list(self._tools.items())):
            if widget.tool_name == tool_name and widget.state is ToolState.RUNNING:
                widget.set_input(tool_input)
                break

    # --- event handlers (all run on the UI thread) ------------------------

    def _event_agent_run_started(self, event: Any) -> None:
        self.app.on_run_started()

    def _event_agent_text_delta(self, event: Any) -> None:
        if self.current_assistant is not None:
            self.current_assistant.stream(str(event.payload.get("delta", "")))

    def _event_agent_tool_call_started(self, event: Any) -> None:
        name = str(event.payload.get("name", "?"))
        call_id = str(event.payload.get("id", ""))
        if self.chat_view is not None:
            widget = self.chat_view.add_tool(name, call_id)
            widget.set_running()
            self._tools[call_id] = widget

    def _event_agent_tool_call_finished(self, event: Any) -> None:
        widget = self._tools.get(str(event.payload.get("id", "")))
        if widget is None:
            return
        # A permission denial already marked the widget FAILED; keep its reason.
        if widget.state not in (ToolState.PENDING, ToolState.RUNNING):
            return
        if event.payload.get("is_error"):
            widget.set_failed(
                output_preview=event.payload.get("output_preview"),
                duration=event.payload.get("duration_seconds"),
            )
        else:
            widget.set_completed(
                output_preview=event.payload.get("output_preview"),
                duration=event.payload.get("duration_seconds"),
            )

    def _event_security_permission_denied(self, event: Any) -> None:
        widget = self._tools.get(str(event.payload.get("id", "")))
        if widget is not None:
            widget.set_failed(
                output_preview=event.payload.get("input_preview"),
                error=event.payload.get("reason") or "permission denied",
            )

    def _event_agent_classified(self, event: Any) -> None:
        self.app.on_classified(event.payload)

    def _event_agent_escalated(self, event: Any) -> None:
        self.app.on_escalated(event.payload)

    def _event_llm_usage(self, event: Any) -> None:
        usage = event.payload.get("usage") or {}
        self.app.on_usage(usage)

    def _event_context_compacted(self, event: Any) -> None:
        self.app.on_compacted(event.payload)

    def _event_agent_cancelled(self, event: Any) -> None:
        self.app.on_cancelled(event.payload)