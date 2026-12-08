"""Rule-matching engine for permission policies (Security Engine).

Pure, filesystem-free matchers — text, regex, path-prefix and domain — used by
the concrete policies in :mod:`kinetic_sdk.security.policy`. Kept separate so
the policy classes stay declarative and the matching logic is independently
unit-testable.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Any
from urllib.parse import urlparse


def _serialise_input(tool_input: dict[str, Any]) -> str:
    """Flatten a tool input to text so patterns can match across all values."""
    try:
        return json.dumps(tool_input, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(tool_input)


def _first_match(patterns: list[str], text: str) -> str | None:
    """Return the first pattern matching *text*, or ``None``.

    Patterns are treated as regular expressions; a pattern that fails to
    compile falls back to plain substring matching so simple strings like
    ``"rm -rf"`` work without escaping.
    """
    for pattern in patterns:
        try:
            if re.search(pattern, text):
                return pattern
        except re.error:
            if pattern in text:
                return pattern
    return None


def _matches_pattern(pattern: str, text: str) -> bool:
    """Match a regex, falling back to literal containment if it is invalid."""
    try:
        return re.search(pattern, text) is not None
    except re.error:
        return pattern in text


def _path_matches_prefix(path: str, prefix: str) -> bool:
    """Return whether *path* is *prefix* itself or is inside it by segment.

    This treats paths as platform-independent **logical** POSIX paths: it
    normalises ``.``/``..`` textually and compares segments. It deliberately
    does **not** touch the filesystem.

    That makes it correct for policy rules (which must stay pure and fast)
    but *not* a filesystem sandbox. Real containment is enforced at the
    execution boundary by the workspace's canonicalising ``resolve``.
    Absolute and relative paths never match each other.
    """
    norm_path = posixpath.normpath(path)
    norm_prefix = posixpath.normpath(prefix)
    if norm_path.startswith("//"):
        norm_path = "/" + norm_path.lstrip("/")
    if norm_prefix.startswith("//"):
        norm_prefix = "/" + norm_prefix.lstrip("/")
    if posixpath.isabs(norm_path) != posixpath.isabs(norm_prefix):
        return False
    if norm_prefix == "/":
        return posixpath.isabs(norm_path)
    if norm_prefix == ".":
        return not norm_path.startswith("..")
    return norm_path == norm_prefix or norm_path.startswith(norm_prefix + "/")


def _input_domain(tool_input: dict[str, Any]) -> str | None:
    """Return a normalised domain from the policy's supported input keys."""
    domain = tool_input.get("domain")
    if isinstance(domain, str) and domain:
        return domain
    url = tool_input.get("url")
    if not isinstance(url, str) or not url:
        return None
    parsed = urlparse(url if "://" in url else f"//{url}")
    return parsed.hostname