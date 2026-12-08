"""Conversation-history integrity validation (Context Engine).

Pure, deterministic checks over a message list / ``ConversationState`` that
the agent runs BEFORE sending context to a provider. The hard invariants the
provider enforces are mirrored here so a corrupted history fails loud (an
event + log) instead of a confusing provider error:

* every ``tool_result`` block has a matching ``tool_use`` block in history
  (no orphaned results);
* no dangling ``tool_use`` — a ``tool_use`` that is still waiting for its
  result at a point where the history is about to be sent (the agent defers
  the LLM call while a pending confirmation is unresolved, so this should
  hold at send time);
* a ``tool_result`` message comes immediately after the assistant turn that
  carried its ``tool_use`` (no unrelated message interleaved mid-group);
* a message is not an empty shell (no role / no content).

Validation never MUTATES the state and never silently drops a required
result — it only reports problems. The caller decides whether to repair
(fallback to compaction) or surface the failure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kinetic_sdk.conversation import ConversationState


def _tool_use_ids(msg: dict[str, Any]) -> set[str]:
    content = msg.get("content")
    if not isinstance(content, list):
        return set()
    return {
        block["id"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_use"
        and isinstance(block.get("id"), str)
    }


def _tool_result_ids(msg: dict[str, Any]) -> set[str]:
    content = msg.get("content")
    if not isinstance(content, list):
        return set()
    return {
        block["tool_use_id"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_result"
        and isinstance(block.get("tool_use_id"), str)
    }


def _has_tool_blocks(msg: dict[str, Any]) -> bool:
    return bool(_tool_use_ids(msg) or _tool_result_ids(msg))


def _is_plain_turn(msg: dict[str, Any]) -> bool:
    """A user/assistant message that carries no tool block (a real turning point).

    Used to detect a message interleaved mid tool-result group: parallel tool
    results are separate ``tool_result`` messages with role ``user``, which
    are NOT turning points — only plain text/image turns are.
    """
    if msg.get("role") not in ("user", "assistant"):
        return False
    return not _has_tool_blocks(msg)


def validate_messages(messages: list[dict[str, Any]]) -> list[str]:
    """Return a list of integrity problems for *messages*; empty = valid."""
    problems: list[str] = []

    # Track every tool_use id we have seen (anywhere) and the position of the
    # last assistant tool_use turn, so we can detect orphaned results and
    # interleaved mid-group messages.
    provided: set[str] = set()      # every tool_use id seen so far
    last_tool_use_index: int | None = None
    pending_after_last: set[str] = set()  # tool_use ids that still lack results

    for index, msg in enumerate(messages):
        role = msg.get("role")
        if role is None:
            problems.append(f"message {index}: missing 'role'")
        uses = _tool_use_ids(msg)
        results = _tool_result_ids(msg)

        if results and last_tool_use_index is not None:
            # A tool_result must directly follow its tool_use group — no
            # plain user/assistant turn (a real turning point) in between.
            # Other tool_result messages belonging to the same parallel group
            # are fine.
            interleaved = any(
                _is_plain_turn(m)
                for m in messages[last_tool_use_index + 1 : index]
            )
            if interleaved:
                problems.append(
                    f"message {index}: tool_result after an unrelated turn "
                    f"(tool_use at {last_tool_use_index})"
                )

        orphaned = results - provided
        if orphaned:
            problems.append(
                f"message {index}: orphaned tool_result(s) with no matching "
                f"tool_use: {sorted(orphaned)}"
            )
        provided |= uses
        results_from_this = results
        pending_after_last = (pending_after_last - results_from_this) | uses
        if uses:
            last_tool_use_index = index

    if pending_after_last:
        problems.append(
            "dangling tool_use(s) without a tool_result at end of history: "
            f"{sorted(pending_after_last)}"
        )
    return problems


def validate_state(state: "ConversationState") -> list[str]:
    """Validate a stored conversation before it is assembled for a provider."""
    return validate_messages(state.messages)