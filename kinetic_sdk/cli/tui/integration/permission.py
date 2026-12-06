"""Permission-prompt bridge between the Agent loop and the TUI.

The SDK's confirmation extension point is the ``ON_PERMISSION_CHECK`` hook:
the Agent loop calls every hook on its worker thread and only proceeds when a
hook answers ``should_continue=True`` (fail-closed otherwise). This module
turns that into a modal prompt.

The UI *never* decides anything: it only relays the policy decision and the
human's Approve/Reject verdict back through the hook. The Agent's
:class:`~kinetic_sdk.security.policy.AllowListPolicy` (and ``--safe``
deny-by-default semantics) are untouched.
"""

from __future__ import annotations

import json
import threading
from typing import Any

from kinetic_sdk.hooks import HookContext, HookResult


class ConfirmationRequest:
    """One pending confirmation, answered from the UI thread."""

    def __init__(
        self,
        tool_name: str,
        tool_input: Any,
        run_id: str | None,
        input_limit: int = 800,
    ) -> None:
        self.tool_name = tool_name
        self.tool_input = tool_input
        self.run_id = run_id
        try:
            self.text = json.dumps(tool_input, indent=2, default=str)
        except (TypeError, ValueError):
            self.text = str(tool_input)
        if len(self.text) > input_limit:
            self.text = self.text[:input_limit] + "…"
        self._decided = threading.Event()
        self._approved = False

    def approve(self) -> None:
        self._approved = True
        self._decided.set()

    def reject(self) -> None:
        self._approved = False
        self._decided.set()

    def wait(self) -> bool:
        self._decided.wait()
        return self._approved


class AskRequest:
    """One pending ask-user question, answered from the UI thread."""

    def __init__(self, question: str) -> None:
        self.question = question
        self.answer = ""
        self._decided = threading.Event()

    def set_answer(self, answer: str) -> None:
        self.answer = answer
        self._decided.set()

    def wait(self) -> str:
        self._decided.wait()
        return self.answer


class PermissionGate:
    """Builds the ``ON_PERMISSION_CHECK`` hook that drives a confirm modal.

    Args:
        app: The Textual app; its ``show_confirmation(request)`` method must
            push a modal that calls :meth:`ConfirmationRequest.approve` /
            ``reject``.
        auto_yes: When ``True``, every prompt is auto-approved (``--yes``).
    """

    def __init__(self, app: Any, auto_yes: bool = False) -> None:
        self._app = app
        self.auto_yes = auto_yes
        self.current: ConfirmationRequest | None = None

    def hook(self, context: HookContext) -> HookResult | None:
        """The ON_PERMISSION_CHECK hook. Blocks until the human decides."""
        if self.auto_yes or context.tool_name is None:
            # ``--yes`` still respects the policy: only hooks that get here
            # were already flagged as requiring confirmation.
            return HookResult(should_continue=True)
        request = ConfirmationRequest(
            context.tool_name, context.tool_input, context.run_id
        )
        self.current = request
        try:
            self._app.call_from_thread(self._app.show_confirmation, request)
        except Exception:
            # App not running / UI unavailable → deny (fail closed).
            return HookResult(should_continue=False)
        approved = request.wait()
        if self.current is request:
            self.current = None
        return HookResult(should_continue=approved)

    def cancel_pending(self) -> None:
        """Reject any open prompt (used when the user interrupts a run)."""
        request = self.current
        if request is not None:
            request.reject()