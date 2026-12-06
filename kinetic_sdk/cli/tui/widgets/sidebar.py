"""Session list items for the collapsible sidebar."""

from __future__ import annotations

from typing import Any, Callable

from rich.text import Text
from textual.widgets import Static

PURPLE = "#a78bfa"
DIM = "#9b9ba3"


class SessionItem(Static):
    """One clickable session row in the sidebar."""

    def __init__(
        self,
        info: Any,
        current_session: str | None = None,
        on_activate: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__("", markup=False, expand=True)
        self.info = info
        self.current = info.id == current_session
        self._on_activate = on_activate
        self._render_item()

    def _render_item(self) -> None:
        marker = "▸" if self.current else " "
        style = "bold #a78bfa" if self.current else "#9b9ba3"
        self.update(Text(f"{marker} {self.info.id}", style=style))

    def on_click(self, event: Any) -> None:
        if self._on_activate is not None:
            self._on_activate(str(self.info.id))