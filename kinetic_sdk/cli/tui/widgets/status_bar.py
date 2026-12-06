"""Bottom status bar: workspace · provider · model · context · tokens · session."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.widgets import Static

DIM = "#9b9ba3"
GREEN = "#4ade80"
YELLOW = "#fbbf24"
RED = "#f87171"


class StatusBar(Static):
    """One-line session/context summary; absent data is omitted."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", markup=False, expand=True, **kwargs)
        self._workspace: str | None = None
        self._provider: str | None = None
        self._model: str | None = None
        self._ctx_used: int | None = None
        self._ctx_limit: int | None = None
        self._tokens_in: int | None = None
        self._tokens_out: int | None = None
        self._session: str | None = None
        self._cost: float | None = None
        # Renderable must be set before the first arrange measures its height.
        self._render_bar()

    def set_workspace(self, path: str | None) -> None:
        self._workspace = path
        self._render_bar()

    def set_provider(self, provider: str | None) -> None:
        self._provider = provider
        self._render_bar()

    def set_model(self, model: str | None) -> None:
        self._model = model
        self._render_bar()

    def set_context(self, used: int | None, limit: int | None) -> None:
        self._ctx_used = used
        self._ctx_limit = limit
        self._render_bar()

    def set_tokens(self, inputs: int | None, outputs: int | None) -> None:
        self._tokens_in = inputs
        self._tokens_out = outputs
        self._render_bar()

    def set_cost(self, cost: float | None) -> None:
        self._cost = cost
        self._render_bar()

    def set_session(self, session: str | None) -> None:
        self._session = session
        self._render_bar()

    def _render_bar(self) -> None:
        line = Text()
        parts: list[tuple[str, str]] = []
        if self._workspace:
            parts.append((self._workspace, DIM))
        if self._provider:
            parts.append((self._provider, DIM))
        if self._model:
            parts.append((self._model, DIM))
        if self._ctx_used is not None:
            used, limit = self._ctx_used, self._ctx_limit
            ratio = (used / limit) if limit else 0.0
            style = GREEN if ratio < 0.6 else YELLOW if ratio < 0.8 else RED
            ctx = f"ctx {used:,}k"
            if limit:
                ctx += f"/{limit:,}k"
            parts.append((ctx, style))
        if self._tokens_in is not None or self._tokens_out is not None:
            tok = f"tok {self._tokens_in or 0:,}→{self._tokens_out or 0:,}"
            parts.append((tok, DIM))
        if self._cost is not None:
            parts.append((f"${self._cost:.4f}", YELLOW))
        if self._session:
            parts.append((f"session {self._session}", DIM))
        for i, (text, style) in enumerate(parts):
            if i:
                line.append(" · ", style=DIM)
            line.append(text, style=style)
        self.update(line)