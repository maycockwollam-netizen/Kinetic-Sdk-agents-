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
ContentKind = Literal[
    "text", "tool_use", "tool_result", "image", "multimodal", "mixed", "empty", "unknown"
]


def _is_compaction_metadata(msg: dict[str, Any]) -> bool:
    """Structural compaction marker (preferred over text sniffing).

    Honoured when present (e.g. a message a host tagged with ``_compaction``);
    the built-in managers tag elided spans textually as a fallback.
    """
    direct = msg.get("_compaction")
    if isinstance(direct, bool) and direct:
        return True
    meta = msg.get("metadata")
    if isinstance(meta, dict) and meta.get("_compaction") is True:
        return True
    return False


def content_kind(msg: dict[str, Any]) -> ContentKind:
    """Classify a message's *content shape* structurally (not by text).

    * ``text`` — plain string (or text-only blocks).
    * ``tool_use`` / ``tool_result`` — an assistant/result turn carrying tool blocks.
    * ``image`` / ``multimodal`` — image-only (or image+text/tool) blocks.
    * ``empty`` — no content / blank string.
    * ``unknown`` — unparseable content.
    """
    content = msg.get("content")
    if isinstance(content, str):
        return "text" if content.strip() else "empty"
    if isinstance(content, list) and content:
        types = {b.get("type", "") for b in content if isinstance(b, dict)} - {""}
        if not types:
            return "unknown"
        if "tool_use" in types and "tool_result" in types:
            return "mixed"
        if "image" in types:
            return "multimodal" if len(types) > 1 else "image"
        if "tool_use" in types:
            return "tool_use"
        if "tool_result" in types:
            return "tool_result"
        return "mixed" if len(types) > 1 else "text"
    return "empty"


def _content_text(msg: dict[str, Any]) -> str:
    """Flatten content to text for the memory/summary marker checks."""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                kind = b.get("type")
                if kind in ("text", None):
                    parts.append(str(b.get("text", "")))
                elif kind == "tool_result" and isinstance(b.get("content"), str):
                    parts.append(b["content"])
            else:
                parts.append(str(b))
        return " ".join(parts)
    return ""


def classify_message(msg: dict[str, Any]) -> MessageKind:
    """Classify a message's *origin*: original / summary / memory / other.

    Decision order (structural before textual):
    1. structured ``_compaction`` metadata -> summary;
    2. ``[Recalled memories]`` retrieval prefix -> memory;
    3. compaction placeholder/summary markers in text -> summary;
    4. any content (text or structured tool/image/multimodal blocks) -> original;
    5. empty/unparseable -> other.
    """
    if _is_compaction_metadata(msg):
        return "summary"
    text = _content_text(msg)
    if text.startswith(_RecalledPrefix):
        return "memory"
    if any(marker in text for marker in _SUMMARY_MARKERS):
        return "summary"
    kind = content_kind(msg)
    if kind in ("text", "tool_use", "tool_result", "image", "multimodal", "mixed"):
        return "original"
    return "other"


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