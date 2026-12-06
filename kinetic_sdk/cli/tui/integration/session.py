"""Helpers to render a saved conversation state back into the chat view.

Used when resuming a session or after ``/reset``: the Agent loads its history
from the store at construction, and the TUI renders ``agent.state.messages``
truthfully (no fake content).
"""

from __future__ import annotations

from typing import Any


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", "")) for block in content if block.get("type") == "text"
        )
    return str(content)


def render_state(view: Any, state: Any) -> int:
    """Append rendered messages from *state* into *view*; returns widget count."""
    count = 0
    for message in state.messages or []:
        role = message.get("role")
        content = message.get("content")
        if role == "user":
            text = _text_of(content).strip()
            if text:
                view.add_user(text)
                count += 1
        elif role == "assistant":
            if isinstance(content, str):
                if content.strip():
                    view.add_assistant(content)
                    count += 1
            else:
                for block in content or []:
                    btype = block.get("type")
                    if btype == "text" and str(block.get("text", "")).strip():
                        view.add_assistant(str(block["text"]))
                        count += 1
                    elif btype == "tool_use":
                        widget = view.add_tool(block.get("name", "?"), str(block.get("id", "")))
                        widget.set_input(block.get("input"))
                        widget.set_completed()
                        count += 1
        elif role == "tool":
            output = str(content)[:400]
            if output:
                view.add_system(f"tool result: {output}")
                count += 1
    return count