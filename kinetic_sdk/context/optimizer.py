"""Context optimiser: safe, cheap history hygiene on top of the context manager.

These are pure helpers — they never mutate an agent in place; the caller
builds a new :class:`~kinetic_sdk.conversation.state.ConversationState` from
their output. They complement (do not replace) the truncation/summarisation
compaction in :mod:`kinetic_sdk.context.manager`.

Safety preserved: user instructions are never dropped, consecutive duplicates
are the only thing removed, tool-result compression truncates *within* a
single message (never un-pairs a tool result from its call).
"""

from __future__ import annotations

from typing import Any

from kinetic_sdk.context.manager import estimate_tokens

#: Keep the head + tail of an over-long tool result around this marker.
_COMPRESS_MARKER = "[... phần giữa đã được cắt bớt ...]"


def dedupe_consecutive(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop consecutive duplicate user messages (repeated identical prompts).

    Only exact duplicates *immediately adjacent* are removed — nothing is
    collapsed across interleaved turns, so no meaning is lost.
    """
    if not messages:
        return []
    out: list[dict[str, Any]] = [messages[0]]
    for message in messages[1:]:
        previous = out[-1]
        if (
            message.get("role") == previous.get("role")
            and message.get("role") == "user"
            and _content_text(message) == _content_text(previous)
        ):
            continue
        out.append(message)
    return out


def compress_tool_outputs(
    messages: list[dict[str, Any]],
    *,
    max_chars: int = 4000,
    keep_head_ratio: float = 0.6,
) -> list[dict[str, Any]]:
    """Truncate over-long ``tool`` role messages, keeping head+tail.

    Each tool message is independent, so a tool call and its result stay
    paired; only the (single) message body is shortened.
    """
    if max_chars <= 0:
        return messages
    result: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "tool":
            result.append(message)
            continue
        text = _content_text(message)
        if len(text) <= max_chars:
            result.append(message)
            continue
        keep_head = int(max_chars * keep_head_ratio)
        keep_tail = max_chars - keep_head
        compressed = (
            text[:keep_head]
            + _COMPRESS_MARKER
            + (text[-keep_tail:] if keep_tail else "")
        )
        result.append({**message, "content": compressed})
    return result


def budget_allocations(*chunks: str, total_tokens: int) -> dict[str, int]:
    """Fair, proportional token budget allocation for a list of chunks.

    Returns a dict of ``index -> allocated_tokens``. Oversized chunks are
    capped at half the total so no single section monopolises the window.
    """
    weights = [max(1, estimate_tokens(chunk)) for chunk in chunks]
    total_weight = sum(weights)
    allocations: dict[str, int] = {}
    for index, weight in enumerate(weights):
        share = int(total_tokens * weight / total_weight) if total_weight else 0
        allocations[str(index)] = min(share, total_tokens // 2)
    return allocations


def _content_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict) and block.get("type") == "text")
    return str(content)