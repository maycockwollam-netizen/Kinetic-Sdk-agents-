"""Evaluator contract + text normalization (PR #187)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from kinetic_sdk.llm.evaluation.models import EvalInstance, EvalResult

_WS = re.compile(r"\s+")


def normalize_text(text: str, *, casefold: bool = True, collapse: bool = True) -> str:
    """Deterministic normalization for exact/contains-style comparisons."""
    if not isinstance(text, str):
        text = ""
    if collapse:
        text = _WS.sub(" ", text).strip()
    if casefold:
        text = text.casefold()
    return text


class Evaluator(ABC):
    """One deterministic (by default) quality check."""

    id: str = "evaluator"
    version: str = "1"

    @abstractmethod
    def evaluate(self, instance: EvalInstance) -> EvalResult: ...

    def __repr__(self) -> str:  # pragma: no cover - debug
        return f"<{type(self).__name__} id={self.id} v{self.version}>"