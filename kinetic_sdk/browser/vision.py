"""Vision + JSON-answer helpers for the Browser Engine.

Pure helpers extracted from ``browser/tool.py``: multimodal turn building,
image decode, and parsing/validating a model's structured (JSON) answer used
by the vision/grounding actions.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from kinetic_sdk.conversation import ConversationState
from kinetic_sdk.tool.validation import validate_value

#: JSON Schema the grounding action asks the vision model to return.
VISION_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "integer", "minimum": 1},
        "action": {"type": "string"},
    },
    "required": ["label", "action"],
    "additionalProperties": False,
}


def vision_message(text: str, images: list[tuple[bytes, str]]) -> list[Any]:
    """A multimodal user turn (text + one or more base64 images).

    ``images`` is a list of ``(image_bytes, media_type)``; the first is the
    "primary" screenshot and the rest are extra blocks (e.g. a before/after
    reference) so a model can compare screenshots in a single turn.
    """
    state = ConversationState()
    first_bytes, first_media = images[0]
    extras = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media,
                "data": base64.b64encode(image_bytes).decode("ascii"),
            },
        }
        for image_bytes, media in images[1:]
    ]
    state.add_user_message_with_image(
        text,
        base64.b64encode(first_bytes).decode("ascii"),
        first_media,
        extra_images=extras or None,
    )
    return state.messages


def decode_image(value: str) -> bytes:
    """Base64 (or data-URI) string -> raw bytes."""
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    return base64.b64decode(value)


def json_prompt(task: str, schema: dict[str, Any] | None) -> str:
    """Append the "return ONLY JSON" instruction (optionally against a schema)."""
    if schema is None:
        return task + (
            "\n\nReturn ONLY a valid JSON value, with no prose and no "
            "markdown code fences."
        )
    return (
        task
        + "\n\nReturn ONLY valid JSON matching exactly this JSON Schema:\n"
        + json.dumps(schema, ensure_ascii=False)
        + "\n\nNo prose, no markdown code fences."
    )


def parse_json_content(
    content: str, schema: dict[str, Any] | None
) -> tuple[Any, str | None]:
    """Parse a JSON model answer (stripping markdown fences) and validate."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text[:4].lower() == "json":
            text = text[4:].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, str(exc)
    if schema is not None:
        errors = validate_value(schema, value)
        if errors:
            return None, "; ".join(errors[:4])
    return value, None