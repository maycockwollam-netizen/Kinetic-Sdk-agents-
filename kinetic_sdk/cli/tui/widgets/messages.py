"""Conversation message widgets rendered inline in the chat view.

Messages are lightweight :class:`~textual.widgets.Static` widgets. Assistant
replies render Markdown (code fences get syntax highlighting via Rich); user
and system lines render plain styled text. Streaming appends deltas to the
assistant message and re-renders it in place.
"""

from __future__ import annotations

from rich.markdown import Markdown
from rich.text import Text
from textual.widgets import Static

USER_STYLE = "bold #4ade80"
SYSTEM_STYLE = "dim italic"
CODE_THEME = "monokai"


def markdown_renderable(text: str) -> Markdown:
    """Build the rich renderable used for assistant/streamed replies."""
    return Markdown(text or "", code_theme=CODE_THEME)


class UserMessage(Static):
    """One user turn, prefixed and coloured."""

    def __init__(self, text: str) -> None:
        self._text = text
        content = Text()
        content.append("you ", style=USER_STYLE)
        content.append(text)
        super().__init__(content, markup=False, expand=True)


class AssistantMessage(Static):
    """One assistant reply; markdown-rendered and streamable."""

    def __init__(self, text: str = "") -> None:
        self._text = text
        super().__init__(markdown_renderable(text), markup=False, expand=True)

    def stream(self, delta: str) -> None:
        """Append a streamed chunk and re-render."""
        self._text += delta
        self.update(markdown_renderable(self._text))


class SystemMessage(Static):
    """A dim status line (slash-command results, compaction notice...)."""

    def __init__(self, text: str) -> None:
        self._text = text
        super().__init__(Text(f"▸ {text}", style=SYSTEM_STYLE), markup=False, expand=True)