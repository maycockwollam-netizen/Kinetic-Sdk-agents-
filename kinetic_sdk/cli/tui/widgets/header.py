"""Top header: KINETIC · session · agent status · model · mode."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.widgets import Static

PURPLE = "#a78bfa"
GREEN = "#4ade80"
YELLOW = "#fbbf24"
DIM = "#9b9ba3"

IDLE = "idle"
RUNNING = "running"
THINKING = "thinking"

_STATUS_STYLE = {
    IDLE: DIM,
    RUNNING: YELLOW,
    THINKING: YELLOW,
}


class KineticHeader(Static):
    """Compact one-line header; empty fields are simply omitted."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", markup=False, expand=True, **kwargs)
        self._session: str | None = None
        self._status: str = IDLE
        self._model: str | None = None
        self._mode: str | None = None
        # Textual measures content height during the very first arrange, so
        # give it a real renderable up front (never an empty/None value).
        self._render_header()

    def set_session(self, session: str | None) -> None:
        self._session = session
        self._render_header()

    def set_status(self, status: str) -> None:
        self._status = status
        self._render_header()

    def set_model(self, model: str | None) -> None:
        self._model = model
        self._render_header()

    def set_mode(self, mode: str | None) -> None:
        self._mode = mode
        self._render_header()

    def _render_header(self) -> None:
        line = Text()
        line.append(" KINETIC ", style=f"bold {PURPLE}")
        if self._session:
            line.append(f" · {self._session}", style="bold")
        if self._status:
            line.append(f" [{self._status}]", style=_STATUS_STYLE.get(self._status, DIM))
        if self._model:
            line.append(f" · {self._model}", style=DIM)
        if self._mode:
            mode_style = f"bold {PURPLE}" if self._mode == "max" else f"bold {GREEN}"
            line.append(f" · {self._mode.upper()}", style=mode_style)
        self.update(line)