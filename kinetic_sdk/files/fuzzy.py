"""Conservative fuzzy text-replacement engine for the Files Engine.

Pure, filesystem-free string matchers used by ``FileTool._str_replace`` for
safe non-exact edits: whitespace-tolerant line matching, indentation
normalisation, and anchored-block recovery — all deliberately conservative
(never guess/replace an ambiguous span).
"""

from __future__ import annotations

import difflib
from typing import Callable


def _line_contents_and_spans(text: str) -> list[tuple[str, int, int, int]]:
    """Return physical-line text plus its start, body-end, and full-end offsets."""
    result: list[tuple[str, int, int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        body_end = offset + len(body)
        result.append((body, offset, body_end, offset + len(line)))
        offset += len(line)
    return result


def _normalise_indentation(line: str) -> str:
    """Represent every non-empty leading space/tab run by one indentation unit."""
    index = 0
    while index < len(line) and line[index] in " \t":
        index += 1
    return (" " if index else "") + line[index:]


def _preserve_newline_style(value: str, reference: str) -> str:
    """Use CRLF for inserted text when editing a CRLF file."""
    if "\r\n" not in reference:
        return value
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")


def _fuzzy_find_details(content: str, old_str: str) -> tuple[str | None, list[tuple[int, int]]]:
    """Find one conservative non-exact match and report its strategy.

    Strategies become progressively looser.  A strategy only wins when it
    produces exactly one candidate; otherwise the next strategy is tried.
    """
    content_lines = _line_contents_and_spans(content)
    old_lines = _line_contents_and_spans(old_str)
    if not content_lines or not old_lines:
        return None, []

    old_bodies = [line[0] for line in old_lines]
    include_final_newline = old_str.endswith(("\n", "\r"))

    def contiguous_matches(transform: Callable[[str], str]) -> list[tuple[int, int]]:
        if len(old_bodies) > len(content_lines):
            return []
        wanted = [transform(line) for line in old_bodies]
        matches: list[tuple[int, int]] = []
        for start_index in range(len(content_lines) - len(wanted) + 1):
            candidate = [
                transform(line[0])
                for line in content_lines[start_index : start_index + len(wanted)]
            ]
            if candidate == wanted:
                last = content_lines[start_index + len(wanted) - 1]
                matches.append((content_lines[start_index][1], last[3] if include_final_newline else last[2]))
        return matches

    strategies: tuple[tuple[str, Callable[[str], str]], ...] = (
        ("line_whitespace_trimmed", lambda line: line.strip(" ")),
        ("indentation_normalized", _normalise_indentation),
    )
    for name, transform in strategies:
        matches = contiguous_matches(transform)
        if len(matches) == 1:
            return name, matches

    if len(old_bodies) >= 3:
        matches = []
        rejected = False
        allowed_delta = max(2, int(len(old_bodies) * 0.2))
        for first_index, first in enumerate(content_lines):
            if first[0] != old_bodies[0]:
                continue
            for last_index in range(first_index + 1, len(content_lines)):
                last = content_lines[last_index]
                if last[0] == old_bodies[-1]:
                    candidate_bodies = [line[0] for line in content_lines[first_index : last_index + 1]]
                    if abs(len(candidate_bodies) - len(old_bodies)) > allowed_delta:
                        rejected = True
                        continue
                    ratio = difflib.SequenceMatcher(
                        None, "\n".join(old_bodies), "\n".join(candidate_bodies)
                    ).ratio()
                    if ratio < 0.6:
                        rejected = True
                        continue
                    matches.append((first[1], last[3] if include_final_newline else last[2]))
        if len(matches) == 1:
            return "anchored_block", matches
        if rejected and not matches:
            return "anchored_block_rejected", []
        return None, matches
    return None, []


def _reindent_fuzzy_replacement(old_str: str, new_str: str, matched: str) -> str | None:
    """Map replacement indentation onto the indentation used by *matched*."""
    old_lines = old_str.splitlines(keepends=True)
    new_lines = new_str.splitlines(keepends=True)
    matched_lines = matched.splitlines(keepends=True)
    if not new_lines:
        return new_str

    def indent(line: str) -> str:
        return line[: len(line) - len(line.lstrip(" \t"))]

    target_indents = [indent(line) for line in matched_lines]
    if not any(target_indents):
        return new_str if not any(indent(line) for line in new_lines) else None
    uses_tabs = any("\t" in value for value in target_indents)
    if uses_tabs and any(" " in value for value in target_indents if value):
        return None
    if len(new_lines) != len(old_lines) or len(matched_lines) != len(old_lines):
        return None

    result: list[str] = []
    for old_line, new_line, target_indent in zip(old_lines, new_lines, target_indents):
        old_indent = indent(old_line)
        new_indent = indent(new_line)
        if not new_indent:
            result.append(new_line)
            continue
        if new_indent == old_indent:
            result.append(target_indent + new_line[len(new_indent) :])
            continue
        if uses_tabs:
            depth = len(new_indent.expandtabs(4)) // 4
            result.append("\t" * depth + new_line[len(new_indent) :])
        else:
            widths = [len(value) for value in target_indents if value]
            width = min(widths) if widths else 0
            if width <= 0:
                return None
            depth = len(new_indent) // 4
            result.append(" " * (width * depth) + new_line[len(new_indent) :])
    return "".join(result)


def _fuzzy_find(content: str, old_str: str) -> list[tuple[int, int]]:
    """Return conservative fuzzy-match spans, or no/ambiguous spans."""
    _, matches = _fuzzy_find_details(content, old_str)
    return matches
