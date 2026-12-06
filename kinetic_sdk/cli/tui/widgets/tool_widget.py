"""A single tool-execution block rendered inside the conversation flow.

Every tool call the agent makes becomes one :class:`ToolCallWidget`. It shows
the tool name, a state icon/label (pending / running / completed / failed /
cancelled) and the measured duration, with a click-to-expand body that reveals
the captured input and the (redacted) output preview. The widget is *display
only* — execution is always driven by the Agent loop, never by this widget.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

from rich.console import Group
from rich.text import Text
from textual.widgets import Static

PURPLE = "#a78bfa"
GREEN = "#4ade80"
RED = "#f87171"
YELLOW = "#fbbf24"
DIM = "#565b66"

#: Collapse detail body beyond this many characters.
MAX_DETAIL_CHARS = 2000


class ToolState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ICON = {
    ToolState.PENDING: "○",
    ToolState.RUNNING: "◐",
    ToolState.COMPLETED: "✓",
    ToolState.FAILED: "✗",
    ToolState.CANCELLED: "✕",
}

_STYLE = {
    ToolState.PENDING: DIM,
    ToolState.RUNNING: YELLOW,
    ToolState.COMPLETED: GREEN,
    ToolState.FAILED: RED,
    ToolState.CANCELLED: DIM,
}


def format_duration(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    return f"{seconds:.1f}s"


def pretty_input(value: Any, limit: int = MAX_DETAIL_CHARS) -> str:
    try:
        text = json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


def _truncate(text: str, limit: int = 500) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


class ToolCallWidget(Static):
    """Collapsible tool-execution block. Click the header to expand/collapse."""

    def __init__(self, name: str, call_id: str) -> None:
        self.tool_name = name
        self.call_id = call_id
        self.state = ToolState.PENDING
        self.input_text: str | None = None
        self.output_preview: str | None = None
        self.error: str | None = None
        self.duration: str | None = None
        self.expanded = False
        super().__init__("", markup=False, expand=True)
        self._refresh_content()

    # --- state transitions -------------------------------------------------

    def set_running(self) -> None:
        self.state = ToolState.RUNNING
        self._refresh_content()

    def set_input(self, value: Any) -> None:
        self.input_text = pretty_input(value)
        self._refresh_content()

    def set_completed(
        self,
        output_preview: str | None = None,
        duration: float | None = None,
    ) -> None:
        self.state = ToolState.COMPLETED
        self.output_preview = _truncate(output_preview) if output_preview else None
        self.duration = format_duration(duration)
        self._refresh_content()

    def set_failed(
        self,
        output_preview: str | None = None,
        error: str | None = None,
        duration: float | None = None,
    ) -> None:
        self.state = ToolState.FAILED
        self.output_preview = _truncate(output_preview) if output_preview else None
        self.error = error or "tool failed"
        self.duration = format_duration(duration)
        self._refresh_content()

    def set_cancelled(self) -> None:
        if self.state in (ToolState.COMPLETED, ToolState.FAILED):
            return
        self.state = ToolState.CANCELLED
        self._refresh_content()

    # --- rendering ---------------------------------------------------------

    def on_click(self, event: Any) -> None:
        self.expanded = not self.expanded
        self._refresh_content()

    def _refresh_content(self) -> None:
        renderable: Any = self._header()
        if self.expanded:
            renderable = Group(*self._body())
        self.update(renderable)

    def _header(self) -> Text:
        line = Text()
        line.append(f" {_ICON[self.state]} ", style=f"bold {_STYLE[self.state]}")
        line.append(self.tool_name, style="bold")
        line.append(" ", "")
        line.append(self.state.value, style=_STYLE[self.state])
        if self.duration:
            line.append(f"  {self.duration}", style=DIM)
        if self.expanded:
            line.append("  ▲", style=DIM)
        else:
            line.append("  ▼", style=DIM)
        return line

    def _body(self) -> list[Any]:
        parts: list[Any] = [self._header()]
        if self.input_text:
            parts.append(Text("input", style=f"bold {PURPLE}"))
            parts.append(Text(self.input_text, style=DIM))
        if self.output_preview:
            parts.append(Text("output", style=f"bold {PURPLE}"))
            parts.append(Text(self.output_preview, style=DIM))
        if self.error:
            parts.append(Text(f"error: {self.error}", style=RED))
        return parts