"""Provider-neutral LLM data models + error classification (LLM Engine).

The conversation-message shape, tool-call / response / stream-event
dataclasses, and the coarse provider-error classifier. Kept separate from
:mod:`kinetic_sdk.llm.client` so the transport stays focused and other
providers can reuse these models without importing the LiteLLM-backed client.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

#: Role of a message in the conversation.
Role = Literal["system", "user", "assistant", "tool"]

#: Coarse provider-error categories used by :func:`classify_llm_error`.
LLMErrorCategory = Literal[
    "transient", "context_overflow", "auth", "quota", "content_policy", "invalid", "unknown"
]

_LLM_ERROR_CATEGORIES = frozenset(get_args(LLMErrorCategory))

_CONTEXT_OVERFLOW_RE = re.compile(
    r"context window|context length|context limit|too long|maximum length|"
    r"token limit|input length|reduce the length|too many tokens|max[_ ]tokens|"
    r"prompt is too large|exceeds.*(?:limit|length)",
    re.IGNORECASE,
)
_RATE_LIMIT_RE = re.compile(r"rate limit|too many requests|throttl|slow down|try again later", re.IGNORECASE)
_QUOTA_RE = re.compile(r"quota|insufficient.*(?:credit|balance)|billing|payment required|402", re.IGNORECASE)
_AUTH_RE = re.compile(r"authentication|unauthorized|invalid api ?key|api ?key.*(?:invalid|missing|expired)", re.IGNORECASE)
_CONTENT_POLICY_RE = re.compile(
    r"content policy|content.?filter|safety|moderation|blocked by", re.IGNORECASE
)


def classify_llm_error(exc: Exception) -> LLMErrorCategory:
    """Map any provider exception to a coarse category.

    Providers report equivalent failures with very different HTTP codes and
    free-form messages (opencode's ``provider-error`` taxonomy is the
    reference), so the status code plus message/class-name heuristics decide
    the right action: retry (transient), compact the context, switch key /
    model (auth/quota), never retry (invalid/content policy), or unknown.

    Errors wrapped by :func:`~kinetic_sdk.llm.errors.to_llm_error` carry an
    authoritative ``category`` derived at wrap time; it takes precedence so a
    wrapper never re-classifies into a different bucket.
    """
    wrapped = getattr(exc, "category", None)
    if wrapped in _LLM_ERROR_CATEGORIES:
        return wrapped  # type: ignore[return-value]
    status = getattr(exc, "status_code", None)
    text = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(status, int):
        if status in (408, 409, 429) or status >= 500:
            return "transient"
        if status == 401:
            return "auth"
        if status == 402:
            return "quota"
        if status == 403:
            if _QUOTA_RE.search(text):
                return "quota"
            if _CONTENT_POLICY_RE.search(text):
                return "content_policy"
            return "auth"
        if status in (400, 404, 413, 422):
            if _CONTEXT_OVERFLOW_RE.search(text):
                return "context_overflow"
            if _RATE_LIMIT_RE.search(text):
                return "transient"
            return "invalid"
    if _RATE_LIMIT_RE.search(text) or any(
        marker in type(exc).__name__.lower()
        for marker in ("timeout", "connection", "unavailable", "ratelimit", "rate_limit")
    ):
        return "transient"
    if _CONTEXT_OVERFLOW_RE.search(text):
        return "context_overflow"
    if _QUOTA_RE.search(text):
        return "quota"
    if _AUTH_RE.search(text):
        return "auth"
    if _CONTENT_POLICY_RE.search(text):
        return "content_policy"
    return "invalid" if isinstance(status, int) else "unknown"


def _is_retryable(exc: Exception) -> bool:
    """Whether *exc* deserves a transient retry (see :func:`classify_llm_error`)."""
    return classify_llm_error(exc) == "transient"


#: A single message in the conversation history. The shape intentionally
#: matches Anthropic's message format (``role`` + ``content`` where ``content``
#: is a list of typed blocks) because that is the most expressive of the
#: common provider formats. Other providers translate to/from it.
Message = dict[str, Any]


@dataclass
class ToolCall:
    """A tool invocation requested by the model.

    Attributes:
        id: Provider-assigned id used to correlate the eventual tool result
            with this call.
        name: Name of the tool to invoke (must match a registered Tool).
        arguments: Parsed arguments object. Parsed from JSON where the
            provider sends a string.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """The model's turn after a ``chat`` call.

    Attributes:
        content: Full assistant text for the turn, concatenated from any
            text blocks the model produced. Empty when the turn only
            requested tool calls.
        tool_calls: Tool calls the model wants executed. Empty when the
            model is done and producing a final text answer.
        stop_reason: Provider-native stop reason (e.g. ``"end_turn"`` or
            ``"tool_use"``). Useful for debugging and tests.
        usage: Token usage info with at least ``input_tokens`` and
            ``output_tokens`` when the provider reports it, optionally a
            best-effort ``cost_usd`` float (see ``LiteLLMClient``).
        raw: The unprocessed provider response, for advanced use.
    """

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    # Values are ints for token counts, float for the optional cost.
    usage: dict[str, Any] = field(default_factory=dict)
    raw: Any = None

    @property
    def reasoning_text(self) -> str | None:
        """Best-effort provider-neutral extraction of hidden reasoning text."""

        def get(value: Any, key: str) -> Any:
            return value.get(key) if isinstance(value, dict) else getattr(value, key, None)

        def extract(value: Any) -> str | None:
            if isinstance(value, str):
                return value or None
            if isinstance(value, list):
                parts = [part for item in value if (part := extract(item))]
                return "\n".join(parts) or None
            if isinstance(value, dict) or value is not None:
                kind = get(value, "type")
                if kind in {"thinking", "reasoning"}:
                    for key in ("thinking", "text", "summary", "content"):
                        found = extract(get(value, key))
                        if found:
                            return found
                for key in ("reasoning", "reasoning_content", "thinking", "content"):
                    found = extract(get(value, key))
                    if found:
                        return found
            return None

        raw = self.raw
        direct = extract(raw)
        if direct:
            return direct
        choices = get(raw, "choices")
        if isinstance(choices, list) and choices:
            return extract(get(choices[0], "message"))
        return None


@dataclass
class StreamEvent:
    """An incremental delta from a streaming response.

    ``type`` is one of:
    - ``"text"``: a chunk of assistant text (``delta`` is the text).
    - ``"tool_call"``: a complete tool call (parsed once the provider has
      finished emitting it; streaming partial tool args is a later stage).
    - ``"done"``: the stream is complete, carries the final :class:`LLMResponse`.
    """

    type: Literal["text", "tool_call", "done"]
    delta: str | ToolCall | LLMResponse | None = None
