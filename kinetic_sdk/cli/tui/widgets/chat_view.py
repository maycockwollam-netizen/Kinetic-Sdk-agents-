"""The scrolling conversation area.

One :class:`ChatView` per chat screen holds every message widget. Assistant
streaming requires a long-lived widget, so :meth:`open_assistant` returns the
new widget and the caller streams deltas into it.
"""

from __future__ import annotations

from textual.containers import VerticalScroll

from kinetic_sdk.cli.tui.widgets.messages import (
    AssistantMessage,
    SystemMessage,
    UserMessage,
)
from kinetic_sdk.cli.tui.widgets.tool_widget import ToolCallWidget


class ChatView(VerticalScroll):
    """Conversation flow: user/assistant/system messages and tool blocks."""

    def add_user(self, text: str) -> None:
        self.mount(UserMessage(text))
        self.scroll_end(animate=False)

    def add_system(self, text: str) -> None:
        self.mount(SystemMessage(text))
        self.scroll_end(animate=False)

    def open_assistant(self) -> AssistantMessage:
        """Mount a fresh assistant widget and return it for streaming."""
        message = AssistantMessage()
        self.mount(message)
        self.scroll_end(animate=False)
        return message

    def add_assistant(self, text: str) -> AssistantMessage:
        """Mount an assistant block with *text* already rendered (slash output)."""
        message = AssistantMessage(text)
        self.mount(message)
        self.scroll_end(animate=False)
        return message

    def add_tool(self, name: str, call_id: str) -> ToolCallWidget:
        widget = ToolCallWidget(name, call_id)
        self.mount(widget)
        self.scroll_end(animate=False)
        return widget

    def clear(self) -> None:
        self.remove_children()

    def total_messages(self) -> int:
        return len(self.children)

    def on_mount(self) -> None:
        self.border_title = "conversation"