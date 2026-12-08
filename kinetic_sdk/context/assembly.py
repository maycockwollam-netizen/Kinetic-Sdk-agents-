"""Deterministic LLM-request assembly for the Context Engine (P0 Assembly).

A single, pure function that builds the ``(system, messages)`` request from a
:class:`ConversationState` with a clear priority order and a classification
of each message as *original* versus *generated* (summary / memory) so the
provider request is stable, de-duplicated and inspectable.

Priority (highest → lowest):
    system prompt → task-specific append (plan/hooks) → retrieved memory →
    conversation history (original order, summaries/memory kept in place).

Determinism + no duplicates are guaranteed: messages are the state's originals
in order (a compaction already replaced the elided span with a single summary
message); this module only *classifies* and *counts*, never reorders or
mutates. The final messages are byte-identical to ``ConversationState.for_llm``
so this is a drop-in, additive layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from kinetic_sdk.conversation import ConversationState

_RecalledPrefix = "[Recalled memories]"
#: Markers used by the built-in compaction managers (see
#: SimpleTruncateContextManager.PLACEHOLDER_TEMPLATE and SummarizingContextManager.SUMMARY_TEMPLATE).
_SUMMARY_MARKERS = ("đã được rút gọn", "đã được tóm tắt")

MessageKind = Literal["original", "summary", "memory", "other"]


def classify_message(msg: dict[str, Any]) -> MessageKind:
    """Classify a message as original / summary / memory / other.

    * ``memory`` — the ``[Recalled memories]`` retrieval-injection turn.
    * ``summary`` — a compaction placeholder/summary (not verbatim history).
    * ``original`` — a normal user/assistant/tool message.
    * ``other`` — a message that is neither (e.g. an empty stub).
    """
    content = msg.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = " ".join(
            str(b.get("text", "")) if isinstance(b, dict) else str(b)
            for b in content
        )
    else:
        return "other"
    if text.startswith(_RecalledPrefix):
        return "memory"
    if any(marker in text for marker in _SUMMARY_MARKERS):
        return "summary"
    if not text.strip():
        return "other"
    return "original"


def build_system_prompt(system_prompt: str | None, task_append: str | None) -> str | None:
    """Return the system prompt (base) with *task_append* appended once.

    Matches the agent's historical behaviour exactly: ``None`` stays ``None``
    when there is no append; a falsy/``None`` base with an append yields just
    the append.
    """
    if not task_append:
        return system_prompt
    return (
        f"{system_prompt}\n\n{task_append}" if system_prompt else task_append
    )


def assemble_request(
    state: "ConversationState", *, task_append: str | None = None
) -> tuple[str | None, list[dict[str, Any]], dict[str, int]]:
    """Build ``(system, messages, stats)`` for an LLM request.

    ``messages`` match :meth:`ConversationState.for_llm()`'s history exactly
    (deterministic, no reordering/no duplication). ``stats`` reports how many
    messages are original vs generated (summary/memory) for observability.
    """
    system = build_system_prompt(state.system_prompt, task_append)
    messages = [dict(m) for m in state.messages]
    stats: dict[str, int] = {
        "messages": len(messages),
        "original": 0,
        "summary": 0,
        "memory": 0,
        "other": 0,
    }
    for msg in messages:
        stats[classify_message(msg)] += 1
    return system, messages, stats