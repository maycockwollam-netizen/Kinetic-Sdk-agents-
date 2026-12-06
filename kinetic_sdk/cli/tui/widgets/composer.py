"""Multi-line input composer with slash-command autocomplete.

Binding conventions:

* ``Enter`` — submit the prompt.
* ``Alt+Enter`` / ``Shift+Enter`` / ``Ctrl+J`` — insert a newline.
* ``Tab`` — complete a slash command (else indents).
* ``Esc`` — cancels the running task (handled by the screen).

The composer keeps its own text between re-renders, so streaming or a resize
never loses what the user is typing.
"""

from __future__ import annotations

from typing import Any, Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Static, TextArea

from kinetic_sdk.cli.tui.slash import SLASH_COMMAND_NAMES

COMMANDS_HINT = "enter send · alt+enter newline · tab complete · esc cancel"
RUNNING_HINT = "running — press esc or ctrl+c to cancel"


class ComposerInput(TextArea):
    """TextArea whose Enter submits instead of inserting a newline."""

    BINDINGS = [
        Binding("alt+enter", "newline", "Newline"),
        Binding("shift+enter", "newline", "Newline"),
        Binding("ctrl+j", "newline", "Newline"),
        Binding("ctrl+enter", "newline", "Newline"),
        Binding("tab", "complete", "Complete"),
    ]

    def __init__(
        self,
        *,
        on_submit: Callable[[str], None] | None = None,
        on_change: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.soft_wrap = True
        self._on_submit = on_submit
        self._on_change = on_change
        self._completions: list[str] = []
        self._completion_index = 0

    # --- key handling -----------------------------------------------------

    async def _on_key(self, event: object) -> None:  # type: ignore[override]
        from textual import events

        if not isinstance(event, events.Key):
            return
        key = event.key
        # Plain Enter submits; modified Enter (alt/ctrl/shift+enter) is handled
        # by the "newline" bindings below, so the key string already differs.
        if key == "enter":
            event.stop()
            event.prevent_default()
            self._submit()
            return
        if key == "tab":
            event.stop()
            event.prevent_default()
            if self._completions:
                self._complete()
            else:
                self.insert("    ")
            self._notify_change()
            return
        await super()._on_key(event)  # type: ignore[misc]
        self._notify_change()

    # --- actions ----------------------------------------------------------

    def action_newline(self) -> None:
        self.insert("\n")
        self._notify_change()

    def action_complete(self) -> None:
        if self._completions:
            self._complete()
            self._notify_change()

    def _submit(self) -> None:
        text = self.text.strip()
        if not text:
            return
        # Swap out synchronously so a re-render never resurrects the text.
        self.text = ""
        self._completions = []
        self._notify_change()
        if self._on_submit is not None:
            self._on_submit(text)

    # --- completion -------------------------------------------------------

    def _first_line(self) -> str:
        return self.text.split("\n", 1)[0]

    def _notify_change(self) -> None:
        self._recompute_completions()
        if self._on_change is not None:
            self._on_change()

    def _recompute_completions(self) -> None:
        first = self._first_line()
        if first.startswith("/") and " " not in first:
            self._completions = [c for c in SLASH_COMMAND_NAMES if c.startswith(first)]
        else:
            self._completions = []
        self._completion_index = 0

    def _complete(self) -> None:
        if not self._completions:
            return
        chosen = self._completions[self._completion_index % len(self._completions)]
        self._completion_index += 1
        lines = self.text.split("\n")
        self.text = "\n".join([chosen, *lines[1:]])


class Composer(Vertical):
    """Input area: the text field plus a one-line hint."""

    def __init__(
        self,
        *,
        on_submit: Callable[[str], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._on_submit = on_submit
        self._on_cancel = on_cancel
        self.running = False

    def compose(self) -> ComposeResult:
        self.input_field = ComposerInput(
            on_submit=self._on_submit,
            on_change=self._refresh_hint,
            id="composer-input",
        )
        yield self.input_field
        yield Static(COMMANDS_HINT, id="composer-hint")

    def on_mount(self) -> None:
        self.border_title = "input"

    def set_running(self, running: bool) -> None:
        self.running = running
        if not running:
            self.input_field.focus()
        self._refresh_hint()

    def submit_from_code(self, text: str) -> None:
        """Submit a programmatically injected prompt (used by tests/slashes)."""
        if self._on_submit is not None:
            self._on_submit(text)

    def _refresh_hint(self) -> None:
        if not self.is_mounted:
            return
        hint = self.query_one("#composer-hint", Static)
        if self.running:
            hint.update(RUNNING_HINT)
        elif self.input_field._completions:
            hint.update("  ".join(self.input_field._completions[:6]))
        else:
            hint.update(COMMANDS_HINT)