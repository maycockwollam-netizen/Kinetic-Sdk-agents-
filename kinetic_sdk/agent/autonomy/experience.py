"""#201 — Agent Experience Optimization engine (interaction + efficiency)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ExperienceOptimizer", "InteractionNote"]


@dataclass(frozen=True)
class InteractionNote:
    kind: str  # progress|status|action|error|approval|recovery|redundant_call
    message: str = ""
    task_id: str = ""


class ExperienceOptimizer:
    """Tracks explanation/status notes and flags redundant model/tool calls."""

    def __init__(self) -> None:
        self._notes: list[InteractionNote] = []
        self._seen_calls: list[tuple[str, str]] = []

    def explain(self, kind: str, message: str, task_id: str = "") -> None:
        self._notes.append(InteractionNote(kind=kind, message=message, task_id=task_id))

    @property
    def notes(self) -> tuple[InteractionNote, ...]:
        return tuple(self._notes)

    def canonical_status(self, completed: int, total: int) -> str:
        if total == 0:
            return "no steps"
        pct = int(completed / total * 100)
        return f"{completed}/{total} steps ({pct}%)"

    def redundant_tool_call(self, tool: str, args_sig: str) -> bool:
        key = (tool, args_sig)
        if key in self._seen_calls:
            return True
        self._seen_calls.append(key)
        return False