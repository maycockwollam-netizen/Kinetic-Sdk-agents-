"""#201 — Agent Experience Optimization engine (interaction + efficiency)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

__all__ = ["ExperienceOptimizer", "InteractionNote"]


@dataclass(frozen=True)
class InteractionNote:
    kind: str  # progress|status|action|error|approval|recovery|redundant_call
    message: str = ""
    task_id: str = ""


class ExperienceOptimizer:
    """Tracks explanation/status notes and flags redundant model/tool calls.

    Both stores are BOUNDED (``max_notes`` / ``max_seen_calls``) with oldest
    first eviction; dropped entries are never uplifting (no unbounded growth).
    """

    DEFAULT_MAX_NOTES = 1000
    DEFAULT_MAX_SEEN_CALLS = 2000

    def __init__(self, *, max_notes: int = DEFAULT_MAX_NOTES,
                 max_seen_calls: int = DEFAULT_MAX_SEEN_CALLS) -> None:
        if max_notes <= 0 or max_seen_calls <= 0:
            raise ValueError("max_notes and max_seen_calls must be positive")
        self._max_notes = max_notes
        self._max_seen_calls = max_seen_calls
        self._notes: deque[InteractionNote] = deque(maxlen=max_notes)
        self._seen_calls: deque[tuple[str, str]] = deque(maxlen=max_seen_calls)
        self._dropped_notes = 0
        self._dropped_calls = 0

    def explain(self, kind: str, message: str, task_id: str = "") -> None:
        if len(self._notes) >= self._max_notes:
            self._dropped_notes += 1
        self._notes.append(InteractionNote(kind=kind, message=message, task_id=task_id))

    @property
    def notes(self) -> tuple[InteractionNote, ...]:
        return tuple(self._notes)

    @property
    def dropped_notes(self) -> int:
        return self._dropped_notes

    def canonical_status(self, completed: int, total: int) -> str:
        if total == 0:
            return "no steps"
        pct = int(completed / total * 100)
        return f"{completed}/{total} steps ({pct}%)"

    def redundant_tool_call(self, tool: str, args_sig: str) -> bool:
        key = (tool, args_sig)
        if key in self._seen_calls:
            return True
        if len(self._seen_calls) >= self._max_seen_calls:
            self._dropped_calls += 1
        self._seen_calls.append(key)
        return False

    @property
    def dropped_calls(self) -> int:
        return self._dropped_calls