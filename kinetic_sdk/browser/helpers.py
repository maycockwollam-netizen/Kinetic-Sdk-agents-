"""Generic pure helpers for the Browser Engine (BrowserTool facade).

Stateless utilities extracted from ``browser/tool.py``: result rendering,
parameter validation, retry policy and verdict classification. The tool class
delegates its private static methods here.
"""

from __future__ import annotations

import json
from typing import Any

MAX_EVALUATE_CHARS = 100_000
DEFAULT_RETRIES = 3


def stringify(value: Any, max_chars: int = MAX_EVALUATE_CHARS) -> str:
    """Render an ``evaluate`` result as a bounded string for the model."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > max_chars:
        text = text[:max_chars] + "...(truncated)"
    return text


def safe_call(callable_: Any, default: Any = "") -> Any:
    """Invoke *callable_* swallowing any exception, returning *default*."""
    try:
        return callable_()
    except Exception:
        return default


def required_string(params: dict[str, Any], name: str) -> str:
    """Return the non-empty string param *name*, else raise ``ValueError``."""
    value = params.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def error_category(error: str) -> str:
    """Classify a browser tool error message into a coarse recovery category."""
    lowered = error.lower()
    if "timeout" in lowered:
        return "timeout"
    if "navigation blocked" in lowered or "not reachable" in lowered:
        return "policy"
    if "does not exist" in lowered or "no such" in lowered:
        return "not_found"
    if "must be" in lowered and "failed" in lowered:
        return "validation"
    if "vision model" in lowered or "invalid json" in lowered or "ground" in lowered:
        return "vision"
    return "unknown"


def is_retryable(exc: BaseException) -> bool:
    """True when an interactive failure is a transient selector/timeout."""
    message = str(exc).lower()
    return "timeout" in message or "waiting for" in message or "element is not" in message


def retry_suffix(retries: int) -> str:
    """Human-readable note appended to retried results."""
    return "" if retries == 0 else f" (after {retries} retries)"


def timeout(params: dict[str, Any]) -> float | None:
    """Per-call timeout param, validated non-negative."""
    value = params.get("timeout")
    if value is None:
        return None
    if not isinstance(value, (int, float)) or value < 0:
        raise ValueError("timeout must be a non-negative number")
    return float(value)


def retries(params: dict[str, Any], default: int = DEFAULT_RETRIES) -> int:
    """Per-call retry count, validated to an integer in ``[0, 10]``."""
    value = params.get("retries", default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 10:
        raise ValueError("retries must be an integer between 0 and 10")
    return value


def classify_verify(text: str) -> str:
    """Map a model's one-token verification verdict to SUCCESS/FAILURE/UNCERTAIN."""
    token = (text or "").strip().upper()
    if token.startswith("YES"):
        return "SUCCESS"
    if token.startswith("NO"):
        return "FAILURE"
    return "UNCERTAIN"