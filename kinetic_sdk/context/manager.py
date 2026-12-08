"""Context-window management (Stage 2 - real implementation).

Keeps the conversation history sent to the LLM within the model's context
window without losing important information. The policy, in order of what is
preserved first:

1. The system prompt (stored on the state, never touched here), the first
   user message (usually the original task), and the N most recent tool
   results (N configurable, default 5).
2. Everything in between is a candidate for compaction once the estimated
   token count crosses a safety threshold of the model's context limit.

Compaction supports simple middle truncation and optional LLM summarisation,
both with provenance metadata.  Optional provider-backed token counters can
confirm tokenizer-specific counts with a safe local fallback; an optional tail
budget selects recent tool results by token cost; and progressive summarisation
retains structured findings across repeated compaction rounds. When requested,
a per-section budget can prioritise oversized tool output, and a structure-aware
compressor preserves useful paths and failures from verbose tool logs.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from kinetic_sdk.context.tokens import default_token_counter
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.event.bus import Event, EventBus
from kinetic_sdk.llm.client import LLMClient, Message
from kinetic_sdk.security.redact import redact_secrets, redact_value

#: Lazy-shared default token counter (bundled Rust BPE, conservative
#: fallback when the extension is absent). Built once so repeated estimation
#: is cheap; used by ``ContextManager._count_tokens`` and the default
#: ``SimpleTruncateContextManager`` path when the caller injects neither a
#: custom ``token_counter`` nor a legacy ``chars_per_token``.
_DEFAULT_COUNTER = default_token_counter()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContextBudget:
    """Fractions of a model context window reserved for each input section."""

    system_prompt: float = 0.10
    history: float = 0.45
    tool_output: float = 0.25
    memory: float = 0.10
    plan: float = 0.05

    def __post_init__(self) -> None:
        values = (self.system_prompt, self.history, self.tool_output, self.memory, self.plan)
        if any(value < 0 for value in values) or sum(values) > 1:
            raise ValueError("context budget fractions must be non-negative and sum to <= 1")


@dataclass
class ToolOutputCompressor:
    """Structure-aware compression which retains paths and failure evidence."""

    preserve_patterns: list[re.Pattern[str]] = field(default_factory=lambda: [
        re.compile(r"(?:[A-Za-z]:\\\\|/|(?:^|\s)[\w.-]+/)[\w./\\\\-]+"),
        re.compile(r"exit(?:ed)?\s*(?:code|with)?\s*[:=]?\s*\d+|returncode\s*=\s*\d+", re.I),
        re.compile(r"(?:Error|Exception|Traceback)[:\s]", re.I),
    ])

    def compress(self, text: str, limit: int) -> str:
        """Return a bounded log while retaining salient complete lines."""
        if len(text) <= limit:
            return text
        lines = text.splitlines(keepends=True)
        important = [i for i, line in enumerate(lines) if any(p.search(line) for p in self.preserve_patterns)]
        if not important:
            return _head_tail(text, limit)
        # Keep the matched line and the first/last line of every contiguous
        # error region, so multiple tracebacks retain useful boundaries.
        keep = set(important)
        for index in important:
            if any(p.search(lines[index]) for p in self.preserve_patterns[1:]):
                start = index
                while start > 0 and lines[start - 1].strip():
                    start -= 1
                end = index
                while end + 1 < len(lines) and lines[end + 1].strip():
                    end += 1
                keep.update((start, end))
        selected = [lines[i] for i in sorted(keep)]
        marker = "[... verbose tool output omitted ...]\n"
        result = marker + "".join(selected) + marker
        if len(result) <= limit:
            return result
        # Lines are evidence: include as many whole prioritized lines as fit.
        out = marker
        for line in selected:
            if len(out) + len(line) + len(marker) > limit:
                continue
            out += line
        return out + marker if len(out) + len(marker) <= limit else out[:limit]


def _head_tail(text: str, limit: int) -> str:
    """Historical head/tail fallback used for unstructured tool output."""
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return text[:head] + SimpleTruncateContextManager.TRUNCATION_MARKER.format(n=omitted) + text[-tail:]


def estimate_tokens(text: str, chars_per_token: int = 4) -> int:
    """Rough token estimate: ``len(text) // chars_per_token``.

    This is a crude heuristic calibrated for English text (~4 chars/token for
    common tokenizers). It tends to UNDERESTIMATE for Vietnamese and code,
    whose tokenizers split differently - treat the result as a lower-bound
    approximation and compensate via the manager's safety threshold. A
    precise ``tiktoken``-backed estimator may be added later as an optional
    dependency; the heuristic stays the zero-dependency default.
    """
    return max(1, len(text) // chars_per_token)


def _stringify_content(content: Any) -> str:
    """Flatten a message's content (str or typed blocks) to text for sizing."""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(content)


def _message_has_tool_result(msg: Message) -> bool:
    """True if the message carries at least one ``tool_result`` block."""
    return bool(_message_tool_result_ids(msg))


def _message_tool_use_ids(msg: Message) -> set[str]:
    """Ids of ``tool_use`` blocks in the message (empty for plain turns)."""
    content = msg.get("content")
    if not isinstance(content, list):
        return set()
    return {
        block["id"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id")
    }


def _message_tool_result_ids(msg: Message) -> set[str]:
    """Ids referenced by ``tool_result`` blocks in the message."""
    content = msg.get("content")
    if not isinstance(content, list):
        return set()
    return {
        block["tool_use_id"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_result"
        and block.get("tool_use_id")
    }


def _message_has_tool_content(msg: Message) -> bool:
    """True if the message carries any tool block (``tool_use`` or result).

    A message like that is unsafe to keep in isolation: providers reject a
    ``tool_use`` whose result was elided and a ``tool_result`` whose use was
    elided, so compaction must never keep such a message on its own.
    """
    return bool(_message_tool_use_ids(msg) or _message_tool_result_ids(msg))


def _is_user_guidance_message(msg: Message) -> bool:
    """True for a human instruction turn (not a tool_result carrier).

    Tool results are stored as ``user`` messages whose content is a list of
    ``tool_result`` blocks; genuine guidance (plain text or an image turn)
    carries no tool block and must survive compaction, otherwise the model
    loses the user's updated instructions mid-conversation.
    """
    return msg.get("role") == "user" and not _message_has_tool_content(msg)


@dataclass
class StructuredSummary:
    """Additive findings retained across progressive compaction rounds."""

    goal: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    files_touched: list[str] = field(default_factory=list)
    errors_encountered: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    work_done: list[str] = field(default_factory=list)
    work_remaining: list[str] = field(default_factory=list)
    pending_tool_calls: list[str] = field(default_factory=list)

    _FIELDS = (
        "goal",
        "decisions",
        "files_touched",
        "errors_encountered",
        "open_questions",
        "work_done",
        "work_remaining",
        "pending_tool_calls",
    )

    def merged(self, newer: "StructuredSummary") -> "StructuredSummary":
        """Return a de-duplicated additive merge, preserving earlier findings."""
        return StructuredSummary(**{
            name: list(dict.fromkeys(getattr(self, name) + getattr(newer, name)))
            for name in self._FIELDS
        })

    @classmethod
    def from_value(cls, value: Any) -> "StructuredSummary | None":
        """Parse metadata/provider JSON defensively; reject malformed values."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            return None
        fields: dict[str, list[str]] = {}
        for name in cls._FIELDS:
            items = value.get(name, [])
            if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
                return None
            fields[name] = items
        return cls(**fields)

    def to_prompt(self) -> str:
        """Render the structure compactly for the next model turn."""
        labels = {
            "goal": "Mục tiêu và yêu cầu gốc",
            "decisions": "Quyết định",
            "files_touched": "Tệp đã chạm",
            "errors_encountered": "Lỗi gặp phải",
            "open_questions": "Câu hỏi còn mở",
            "work_done": "Đã hoàn thành",
            "work_remaining": "Chưa hoàn thành",
            "pending_tool_calls": "Tool đang chờ xử lý",
        }
        lines = [f"{labels[name]}: " + ("; ".join(getattr(self, name)) or "Không có") for name in self._FIELDS]
        return "Tóm tắt luỹ tiến:\n" + "\n".join(lines)

    def limited(self, max_chars: int, max_items_per_field: int) -> "StructuredSummary":
        """Keep recent complete findings within the structured-summary budget.

        Findings are never sliced: when a budget is exceeded, the oldest
        complete item of a field is removed.  This prevents the newest error
        or question from disappearing at the end of a character-truncated
        prompt.
        """
        values = {
            name: list(getattr(self, name)[-max_items_per_field:])
            for name in self._FIELDS
        }
        result = StructuredSummary(**values)
        while len(result.to_prompt()) > max_chars:
            candidates = [name for name in self._FIELDS if values[name]]
            if not candidates:
                break
            # Remove the oldest item from the most verbose eligible field.
            name = max(candidates, key=lambda field_name: len(values[field_name]))
            values[name].pop(0)
            result = StructuredSummary(**values)
        return result


class ProgressiveSummarizer:
    """LLM-backed structured summarizer that additively merges prior findings."""

    alias = "kinetic-progressive-summarizer-v1"

    MESSAGE_CONTENT_LIMIT = 2_000

    def __init__(self, llm: LLMClient, max_tokens: int = 800, max_input_chars: int = 60_000) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if max_input_chars < 1:
            raise ValueError("max_input_chars must be >= 1")
        self.llm = llm
        self.max_tokens = max_tokens
        self.max_input_chars = max_input_chars

    def summarize(
        self, elided: list[Message], previous: StructuredSummary | None
    ) -> StructuredSummary:
        """Extract new JSON findings and merge them without dropping *previous*."""
        instructions = (
            "Trích xuất thông tin mới từ đoạn hội thoại thành JSON hợp lệ, chỉ với "
            "các mảng chuỗi: goal, decisions, files_touched, errors_encountered, "
            "open_questions, work_done, work_remaining, pending_tool_calls. goal "
            "phải giữ nguyên văn mục tiêu/yêu cầu gốc của người dùng. work_done: "
            "công việc/tiến triển đã hoàn thành. work_remaining: việc chưa xong cần "
            "làm tiếp. pending_tool_calls: tool call đang chờ kết quả. "
            "Không thêm thông tin mới. Không lặp lại tóm tắt cũ."
        )
        accumulated = previous or StructuredSummary()
        for batch in self._batches(elided):
            previous_json = {name: getattr(accumulated, name) for name in StructuredSummary._FIELDS}
            body = (
                "Tóm tắt có cấu trúc trước đó:\n"
                + json.dumps(previous_json, ensure_ascii=False)
                + "\nĐoạn hội thoại mới cần hợp nhất:\n"
                + json.dumps(batch, ensure_ascii=False, default=str)
            )
            response = self.llm.chat(
                messages=[{"role": "user", "content": body}],
                system=instructions,
                max_tokens=self.max_tokens,
            )
            parsed = self._parse_response(response.content)
            if parsed is None:
                raise ValueError("progressive summarizer returned invalid JSON schema")
            accumulated = accumulated.merged(parsed)
        return accumulated

    def _batches(self, messages: list[Message]) -> list[list[Message]]:
        """Bound each message and divide consecutive messages into safe calls."""
        bounded = [self._bounded_message(message) for message in messages]
        # Reserve room for the accumulated JSON and fixed prompt labels.  A
        # deliberately conservative 20k payload cap also leaves a generous
        # completion/context margin for small summarizer models, rather than
        # trying to fill their entire advertised context window.
        batch_limit = max(1, min(self.max_input_chars - 8_000, 20_000))
        batches: list[list[Message]] = []
        batch: list[Message] = []
        size = 0
        for message in bounded:
            message_size = len(json.dumps(message, ensure_ascii=False, default=str))
            if batch and size + message_size > batch_limit:
                batches.append(batch)
                batch, size = [], 0
            batch.append(message)
            size += message_size
        if batch:
            batches.append(batch)
        return batches

    @classmethod
    def _bounded_message(cls, message: Message) -> Message:
        result = dict(message)
        content = _stringify_content(message.get("content"))
        if len(content) > cls.MESSAGE_CONTENT_LIMIT:
            content = _head_tail(content, cls.MESSAGE_CONTENT_LIMIT)
        result["content"] = content
        return result

    @staticmethod
    def _parse_response(content: Any) -> StructuredSummary | None:
        if not isinstance(content, str):
            return None
        # Providers commonly wrap otherwise valid JSON in markdown/prose.
        clean = re.sub(r"```(?:json)?\s*|```", "", content, flags=re.IGNORECASE).strip()
        start = clean.find("{")
        if start < 0:
            return None
        try:
            value, _ = json.JSONDecoder().raw_decode(clean[start:])
        except json.JSONDecodeError:
            return None
        return StructuredSummary.from_value(value)


class ContextSummarizer(Protocol):
    """Summarizes an elided conversation span for context compaction.

    Implementations are intentionally tiny and injectable so tests can use a
    deterministic fake while SDK users can pass an LLM-backed summarizer. They
    should return a concise human-readable summary. Empty strings are treated as
    failure by :class:`SummarizingContextManager` and trigger truncation fallback.
    """

    def summarize(self, messages: list[Message]) -> str:
        """Return a short summary of *messages*."""
        ...


class LLMContextSummarizer:
    """LLM-backed summarizer for elided conversation spans.

    The caller injects an :class:`~kinetic_sdk.llm.client.LLMClient`, keeping
    this module provider-neutral and avoiding any hard dependency on ``litellm``.
    The public ``alias`` mirrors the classifier pattern: logs/config can refer
    to the summarizer by a stable SDK alias instead of leaking a concrete model
    name.
    """

    alias = "kinetic-context-summarizer-v1"

    def __init__(self, client: LLMClient, max_tokens: int = 150) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.client = client
        self.max_tokens = max_tokens

    def summarize(self, messages: list[Message]) -> str:
        """Ask the injected LLM for a 1-2 sentence Vietnamese summary."""
        instructions = (
            "Tóm tắt phần hội thoại đã bị rút gọn trong 1-2 câu tiếng Việt. "
            "Giữ lại mục tiêu, quyết định quan trọng, lỗi/tool result đáng chú ý, "
            "và thông tin mà agent cần để tiếp tục. Không thêm thông tin mới."
        )
        body = json.dumps(messages, ensure_ascii=False, default=str)
        response = self.client.chat(
            messages=[{"role": "user", "content": f"Đoạn hội thoại cần tóm tắt:\n{body}"}],
            system=instructions,
            max_tokens=self.max_tokens,
        )
        return (response.content or "").strip()


class ContextManager(ABC):
    """Interface for context-window management strategies.

    Implementations decide *when* the history is getting too big
    (:meth:`should_compact`) and produce a *new*, reduced
    :class:`ConversationState` (:meth:`compact`). Compaction is
    immutable-style: the original state object is never modified, so callers
    holding a reference to it are unaffected.
    """

    @abstractmethod
    def should_compact(self, state: ConversationState, model_context_limit: int) -> bool:
        """Decide whether *state* needs compaction.

        Compares the estimated token count of the current history against
        *model_context_limit* using a safety threshold (e.g. 80% of the
        limit) rather than waiting until the window is completely full.
        """

    @abstractmethod
    def compact(self, state: ConversationState) -> ConversationState:
        """Return a NEW, reduced copy of *state*; never mutates the original."""

    # --- shared helpers ------------------------------------------------

    def _count_tokens(self, text: str) -> int:
        """Count tokens of one text chunk; overridable per implementation.

        Defaults to the shared real tokenizer (bundled Rust BPE with a safe
        fallback) rather than the bare character heuristic.
        """
        return _DEFAULT_COUNTER(text)

    def estimate_state_tokens(self, state: ConversationState) -> int:
        """Estimated total tokens of system prompt + all messages."""
        total = 0
        if state.system_prompt:
            total += self._count_tokens(state.system_prompt)
        for msg in state.messages:
            total += self._count_tokens(_stringify_content(msg.get("content")))
        return total

    def budget_report(self, state: ConversationState) -> dict[str, float]:
        """Return each section's share of the current estimated context.

        Memory and plan are read from optional state metadata, allowing hosts
        that inject either section outside normal history to expose it without
        changing the conversation wire format.
        """
        sections = self._budget_sections(state)
        counts = {name: self._count_tokens(_stringify_content(value)) for name, value in sections.items()}
        total = sum(counts.values())
        return {name: count / total if total else 0.0 for name, count in counts.items()}

    @staticmethod
    def _budget_sections(state: ConversationState) -> dict[str, Any]:
        """Split state into budget categories without altering its wire form."""
        sections: dict[str, Any] = {"system_prompt": state.system_prompt or "", "history": "", "tool_output": "",
                                    "memory": "", "plan": state.metadata.get("plan", "")}
        for message in state.messages:
            content = message.get("content")
            if isinstance(content, str) and content.startswith("[Recalled memories]"):
                sections["memory"] += content
                continue
            if isinstance(content, list):
                tool_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                other_blocks = [b for b in content if b not in tool_blocks]
                sections["tool_output"] += _stringify_content(tool_blocks)
                sections["history"] += _stringify_content(other_blocks)
            else:
                sections["history"] += _stringify_content(content)
        return sections


class NoopContextManager(ContextManager):
    """Never compacts. Useful as an opt-out or in tests."""

    def should_compact(self, state: ConversationState, model_context_limit: int) -> bool:
        """Always returns False."""
        return False

    def compact(self, state: ConversationState) -> ConversationState:
        """Returns a shallow copy of *state* unchanged."""
        return ConversationState(
            system_prompt=state.system_prompt,
            messages=[dict(m) for m in state.messages],
            max_messages=state.max_messages,
            metadata=dict(state.metadata),
        )


class SimpleTruncateContextManager(ContextManager):
    """Truncation-based compaction, the Stage 2 default.

    Args:
        keep_last_tool_results: How many of the most recent tool-result
            messages are always preserved (default 5). Their immediate
            neighbours (the assistant ``tool_use`` turn etc.) are kept too
            when they fall inside the protected tail.
        safety_threshold: Fraction of ``model_context_limit`` at which
            :meth:`should_compact` fires (default 0.8). Below 1.0 so the
            loop compacts early instead of riding the window edge.
        chars_per_token: Heuristic divisor for :func:`estimate_tokens`.
        token_counter: Optional callable ``str -> int`` replacing the
            heuristic entirely (e.g.
            :class:`~kinetic_sdk.context.tokens.ProviderTokenCounter`). When
            set, ``chars_per_token`` is unused.
        tail_token_budget: Optional fraction of the most recently supplied
            context limit reserved for the tool-result tail. When set, it
            selects newest results by token cost, capped by
            ``keep_last_tool_results``; ``None`` preserves historical count
            based behaviour.
        keep_user_messages: When True (default), every human guidance turn in
            the elided middle span survives compaction verbatim (the model
            never loses updated instructions). Only assistant/tool/system
            messages are replaced by the placeholder; the placeholder count
            reflects those elided messages.

    Compaction keeps, in order: the first message (normally the original
    user request), every intermediate human guidance turn (when
    ``keep_user_messages``), and the tail of the conversation starting just
    before the Nth-from-last tool result. The assistant/tool/system span in
    between is replaced by a single placeholder message so the model still
    sees that something was elided.
    """

    PLACEHOLDER_TEMPLATE = "[{n} tin nhắn trước đó đã được rút gọn]"

    def __init__(
        self,
        keep_last_tool_results: int = 5,
        safety_threshold: float = 0.8,
        chars_per_token: int = 4,
        token_counter: Callable[[str], int] | None = None,
        max_tool_result_chars: int | None = None,
        budget: ContextBudget | None = None,
        tool_output_compressor: ToolOutputCompressor | None = None,
        tail_token_budget: float | None = None,
        keep_user_messages: bool = True,
        output_token_reserve: int = 0,
        system_token_reserve: int = 0,
    ) -> None:
        if keep_last_tool_results < 0:
            raise ValueError("keep_last_tool_results must be >= 0")
        if not 0 < safety_threshold <= 1:
            raise ValueError("safety_threshold must be in (0, 1]")
        if chars_per_token < 1:
            raise ValueError("chars_per_token must be >= 1")
        if max_tool_result_chars is not None and max_tool_result_chars < 100:
            raise ValueError("max_tool_result_chars must be >= 100 or None")
        if tail_token_budget is not None and not 0 < tail_token_budget <= 1:
            raise ValueError("tail_token_budget must be in (0, 1] or None")
        if output_token_reserve < 0 or system_token_reserve < 0:
            raise ValueError("token reserves must be non-negative")
        self.keep_last_tool_results = keep_last_tool_results
        self.safety_threshold = safety_threshold
        self.chars_per_token = chars_per_token
        # Default path: the shared real tokenizer. An explicit custom
        # ``token_counter`` always wins; a legacy ``chars_per_token`` (other
        # than its default) keeps the historical character heuristic.
        self.token_counter = (
            token_counter
            if token_counter is not None
            else (_DEFAULT_COUNTER if chars_per_token == 4 else None)
        )
        self.output_token_reserve = output_token_reserve
        self.system_token_reserve = system_token_reserve
        #: When set, every kept ``tool_result`` whose text exceeds this many
        #: characters is cut to head + marker + tail. This is what saves a
        #: conversation whose protected tail alone overflows the window
        #: (e.g. 5 huge build logs) - eliding messages cannot help there.
        self.max_tool_result_chars = max_tool_result_chars
        self.budget = budget
        self.tool_output_compressor = tool_output_compressor
        self.tail_token_budget = tail_token_budget
        self.keep_user_messages = keep_user_messages
        self._budget_context_limit: int | None = None

    def _count_tokens(self, text: str) -> int:
        if self.token_counter is not None:
            return self.token_counter(text)
        return estimate_tokens(text, self.chars_per_token)

    # --- ContextManager interface ---------------------------------------

    def should_compact(self, state: ConversationState, model_context_limit: int) -> bool:
        """True when the estimate crosses ``safety_threshold`` of the limit.

        ``output_token_reserve`` + ``system_token_reserve`` are subtracted
        from the model window first, so compaction triggers EARLIER — before
        the input history plus the (unestimated) output/system budget could
        overflow the provider window.
        """
        if model_context_limit <= 0:
            raise ValueError("model_context_limit must be positive")
        self._budget_context_limit = model_context_limit
        effective = max(
            0,
            model_context_limit - self.output_token_reserve - self.system_token_reserve,
        )
        if self.budget is not None:
            counts = self._budget_token_counts(state)
            allocations = self._budget_allocations(effective)
            return any(counts[name] >= allocations[name] for name in counts)
        budget = effective * self.safety_threshold
        return self.estimate_state_tokens(state) >= budget

    def compact(self, state: ConversationState) -> ConversationState:
        """Drop the middle of the history, keeping head + recent tail.

        The tail starts at (or just before) the Nth-most-recent tool result;
        the head is the first message if it does not overlap the tail. A
        single placeholder message records how many messages were elided.
        Edge cases (0-2 messages, or everything protected) return an
        unchanged copy.

        Tool-block integrity is guaranteed: the tail is widened so every
        kept ``tool_result`` keeps its ``tool_use`` (parallel tool calls are
        never split across the elision boundary), and the head is only kept
        when it carries no tool blocks. Providers reject histories with
        dangling tool references, so violating this would fail the next LLM
        call outright.
        """
        self._last_truncated_count = 0
        messages = state.messages
        if self.budget is not None and self._budget_context_limit is not None:
            # Tool logs are independent evidence and can be reduced without
            # discarding conversational history.  Do this before any middle cut.
            reduced = self._compact_tool_output_to_budget(list(messages))
            if reduced != messages:
                return self._copy(state, reduced)
        if len(messages) <= 2:
            return self._copy(state, self._truncate_oversized_tool_results(list(messages)))

        tail_start = self._tail_start(messages)
        head_end = (
            1
            if tail_start > 0 and not _message_has_tool_content(messages[0])
            else 0
        )
        middle = messages[head_end:tail_start]
        if not middle:
            return self._copy(state, self._truncate_oversized_tool_results(list(messages)))

        kept = [dict(m) for m in messages[:head_end]]
        if self.keep_user_messages:
            kept.extend(dict(m) for m in middle if _is_user_guidance_message(m))
        elided = [
            m
            for m in middle
            if not (self.keep_user_messages and _is_user_guidance_message(m))
        ]
        if not elided:
            # Nothing was dropped (everything worth keeping is already in
            # ``kept``); oversized tool results may still need trimming.
            return self._copy(state, self._truncate_oversized_tool_results(list(messages)))

        kept.append(self._elided_message(elided, len(elided)))
        kept.extend(dict(m) for m in messages[tail_start:])
        return self._copy(state, self._truncate_oversized_tool_results(kept))

    def _elided_message(self, elided: list[Message], removed: int) -> Message:
        """The single message replacing the dropped middle span.

        Subclasses override this to carry richer content (e.g. a summary).
        """
        return {
            "role": "user",
            "content": self.PLACEHOLDER_TEMPLATE.format(n=removed),
            "_compaction": {"kind": "truncated", "source_message_count": removed},
        }

    # --- internals --------------------------------------------------------

    def _tail_start(self, messages: list[Message]) -> int:
        """Index where the protected tail begins.

        One message before the Nth-from-last tool result (to also keep the
        assistant turn that requested it), clamped so the tail is never the
        whole conversation when compaction is actually needed, then widened
        to a parallel-group boundary by :meth:`_expand_to_group_boundary`.
        """
        n = len(messages)
        if self.keep_last_tool_results == 0:
            return n  # nothing tool-specific to protect; head+placeholder only
        tool_result_idx = [
            i for i, msg in enumerate(messages) if _message_has_tool_result(msg)
        ]
        if self.tail_token_budget is not None and self._budget_context_limit is not None:
            allowed = self._budget_context_limit * self.tail_token_budget
            selected: list[int] = []
            total = 0
            for index in reversed(tool_result_idx):
                if len(selected) >= self.keep_last_tool_results:
                    break
                cost = self._count_tokens(_stringify_content(messages[index].get("content")))
                if total + cost > allowed:
                    break
                selected.append(index)
                total += cost
            if selected:
                anchor = selected[-1]
            else:
                anchor = n - 1
        elif len(tool_result_idx) >= self.keep_last_tool_results:
            anchor = tool_result_idx[-self.keep_last_tool_results]
        elif tool_result_idx:
            anchor = tool_result_idx[0]
        else:
            anchor = n - 1
        start = max(0, min(anchor - 1, n - 1))
        return self._expand_to_group_boundary(messages, start)

    @staticmethod
    def _expand_to_group_boundary(messages: list[Message], start: int) -> int:
        """Move *start* back until no kept ``tool_result`` is orphaned.

        Parallel tool calls are stored as ONE assistant message carrying N
        ``tool_use`` blocks followed by N separate ``tool_result`` messages.
        A naive anchor can therefore land mid-group — keeping results whose
        ``tool_use`` was elided, which every provider rejects with a 400.
        We walk the boundary back until every ``tool_result`` in the tail
        has its ``tool_use`` inside the tail. If the references can never be
        resolved (e.g. a history already corrupted by an older buggy
        compaction), *start* reaches 0 and :meth:`compact` returns the state
        unchanged — degrading to no compaction instead of emitting an
        invalid history.
        """
        needed: set[str] = set()
        provided: set[str] = set()
        for msg in messages[start:]:
            needed |= _message_tool_result_ids(msg)
            provided |= _message_tool_use_ids(msg)
        while start > 0 and not needed <= provided:
            start -= 1
            needed |= _message_tool_result_ids(messages[start])
            provided |= _message_tool_use_ids(messages[start])
        return start

    TRUNCATION_MARKER = "\n[... {n} ký tự ở giữa đã được cắt bớt ...]\n"

    def _truncate_oversized_tool_results(self, messages: list[Message]) -> list[Message]:
        """Cut oversized ``tool_result`` text blocks to head + marker + tail.

        No-op when ``max_tool_result_chars`` is unset. Original messages are
        never mutated: messages needing a cut get a fresh dict + content list.
        """
        if self.max_tool_result_chars is None:
            return messages
        out: list[Message] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list) or not any(
                isinstance(b, dict)
                and b.get("type") == "tool_result"
                and isinstance(b.get("content"), str)
                and len(b["content"]) > self.max_tool_result_chars
                for b in content
            ):
                out.append(msg)
                continue
            self._last_truncated_count += sum(
                1
                for b in content
                if isinstance(b, dict)
                and b.get("type") == "tool_result"
                and isinstance(b.get("content"), str)
                and len(b["content"]) > self.max_tool_result_chars
            )
            new_content = [
                self._truncate_block(b) if isinstance(b, dict) else b
                for b in content
            ]
            out.append({**msg, "content": new_content})
        return out

    def _truncate_block(self, block: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of a ``tool_result`` block with its text trimmed."""
        if block.get("type") != "tool_result" or not isinstance(block.get("content"), str):
            return block
        text = block["content"]
        limit = self.max_tool_result_chars
        assert limit is not None  # guarded by the caller
        if len(text) <= limit:
            return block
        compressed = self.tool_output_compressor.compress(text, limit) if self.tool_output_compressor else _head_tail(text, limit)
        return {
            **block,
            "content": compressed,
            "_compaction": {"kind": "truncated", "omitted_chars": len(text) - len(compressed)},
        }

    def _budget_allocations(self, limit: int) -> dict[str, float]:
        assert self.budget is not None
        return {name: limit * getattr(self.budget, name) for name in ("system_prompt", "history", "tool_output", "memory", "plan")}

    def _budget_token_counts(self, state: ConversationState) -> dict[str, int]:
        return {
            name: self._count_tokens(_stringify_content(value))
            for name, value in self._budget_sections(state).items()
        }

    def _compact_tool_output_to_budget(self, messages: list[Message]) -> list[Message]:
        assert self._budget_context_limit is not None and self.budget is not None
        allowed_chars = max(100, int(self._budget_context_limit * self.budget.tool_output * self.chars_per_token))
        blocks: list[tuple[int, int, str]] = []
        total = 0
        for mi, msg in enumerate(messages):
            if isinstance(msg.get("content"), list):
                for bi, block in enumerate(msg["content"]):
                    if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), str):
                        blocks.append((mi, bi, block["content"]))
                        total += len(block["content"])
        if total <= allowed_chars:
            return messages
        out = [dict(msg) for msg in messages]
        # Reduce oldest output first, leaving newest evidence as intact as possible.
        remaining = total
        for mi, bi, text in blocks:
            if remaining <= allowed_chars:
                break
            target = max(100, len(text) - (remaining - allowed_chars))
            if target >= len(text):
                continue
            content = list(out[mi]["content"])
            original = content[bi]
            assert isinstance(original, dict)
            saved_limit = self.max_tool_result_chars
            self.max_tool_result_chars = target
            content[bi] = self._truncate_block(original)
            self.max_tool_result_chars = saved_limit
            out[mi] = {**out[mi], "content": content}
            remaining -= len(text) - len(content[bi]["content"])
        return out

    @staticmethod
    def _copy(state: ConversationState, messages: list[Message]) -> ConversationState:
        """Build a new state with fresh list/dict containers (immutable-style)."""
        return ConversationState(
            system_prompt=state.system_prompt,
            messages=messages,
            max_messages=state.max_messages,
            metadata=dict(state.metadata),
        )


class SummarizingContextManager(SimpleTruncateContextManager):
    """Summarization-based compaction with safe truncation fallback.

    When a summarizer is configured, the dropped middle span is replaced by a
    concise summary instead of a plain placeholder. Pass either a ready-made
    :class:`ContextSummarizer` (``summarizer``) or a plain
    :class:`~kinetic_sdk.llm.client.LLMClient` (``summarizer_client``, wrapped
    in :class:`LLMContextSummarizer` with a low ``summary_max_tokens`` cap) so
    SDK users can pick a cheap/fast model for summaries, mirroring the
    classifier pattern. Passing both raises ``ValueError``.

    Safety rails, in line with the rest of the SDK:

    * The elided span is scrubbed with
      :func:`~kinetic_sdk.security.redact.redact_value` before it leaves the
      process — tool results may carry credentials and the summarizer is a
      separate model call that does not need them.
    * Any summarizer failure (exception, non-string or empty summary) falls
      back to :class:`SimpleTruncateContextManager`'s static placeholder
      instead of crashing ``compact()``, and emits
      ``context.summarization_failed`` on ``event_bus`` (when configured) so
      the failure can be traced via the observability module.
    """

    SUMMARY_TEMPLATE = "[{n} tin nhắn trước đó đã được tóm tắt: {summary}]"

    #: Event emitted when summarization fails and truncation fallback kicks in.
    FAILURE_EVENT = "context.summarization_failed"

    def __init__(
        self,
        keep_last_tool_results: int = 5,
        safety_threshold: float = 0.8,
        chars_per_token: int = 4,
        summarizer: ContextSummarizer | ProgressiveSummarizer | None = None,
        summarizer_client: LLMClient | None = None,
        event_bus: EventBus | None = None,
        max_summary_chars: int = 1_000,
        max_structured_chars: int = 4_000,
        max_items_per_field: int = 30,
        summary_max_tokens: int = 150,
        token_counter: Callable[[str], int] | None = None,
        max_tool_result_chars: int | None = None,
        budget: ContextBudget | None = None,
        tool_output_compressor: ToolOutputCompressor | None = None,
        tail_token_budget: float | None = None,
        keep_user_messages: bool = True,
    ) -> None:
        super().__init__(
            keep_last_tool_results=keep_last_tool_results,
            safety_threshold=safety_threshold,
            chars_per_token=chars_per_token,
            token_counter=token_counter,
            max_tool_result_chars=max_tool_result_chars,
            budget=budget,
            tool_output_compressor=tool_output_compressor,
            tail_token_budget=tail_token_budget,
            keep_user_messages=keep_user_messages,
        )
        if summarizer is not None and summarizer_client is not None:
            raise ValueError("pass either `summarizer` or `summarizer_client`, not both")
        if summarizer is None and summarizer_client is not None:
            summarizer = LLMContextSummarizer(summarizer_client, max_tokens=summary_max_tokens)
        if max_summary_chars < 1:
            raise ValueError("max_summary_chars must be >= 1")
        if max_structured_chars < 1:
            raise ValueError("max_structured_chars must be >= 1")
        if max_items_per_field < 1:
            raise ValueError("max_items_per_field must be >= 1")
        self.summarizer = summarizer
        self.event_bus = event_bus
        self.max_summary_chars = max_summary_chars
        self.max_structured_chars = max_structured_chars
        self.max_items_per_field = max_items_per_field

    def _elided_message(self, elided: list[Message], removed: int) -> Message:
        summary = self._summarize(elided)
        if not summary:
            return super()._elided_message(elided, removed)
        return {
            "role": "user",
            "content": self.SUMMARY_TEMPLATE.format(n=removed, summary=summary),
            "_compaction": {"kind": "summary", "source_message_count": removed},
        }

    def compact(self, state: ConversationState) -> ConversationState:
        """Compact and persist an optional structured summary in metadata."""
        self._progressive_previous = StructuredSummary.from_value(
            state.metadata.get("structured_summary")
        )
        self._progressive_result: StructuredSummary | None = None
        compacted = super().compact(state)
        if self._progressive_result is not None:
            metadata = dict(compacted.metadata)
            metadata["structured_summary"] = self._progressive_result
            return ConversationState(
                system_prompt=compacted.system_prompt,
                messages=compacted.messages,
                max_messages=compacted.max_messages,
                metadata=metadata,
            )
        return compacted

    def _summarize(self, messages: list[Message]) -> str:
        if self.summarizer is None:
            return ""
        # Scrub credentials out of the span before it is sent to another model.
        redacted = [redact_value(dict(m)) for m in messages]
        try:
            if isinstance(self.summarizer, ProgressiveSummarizer):
                structured = self.summarizer.summarize(
                    redacted, getattr(self, "_progressive_previous", None)
                )
                self._progressive_result = structured.limited(
                    self.max_structured_chars, self.max_items_per_field
                )
                summary = self._progressive_result.to_prompt()
            else:
                summary = self.summarizer.summarize(redacted)
        except Exception as exc:  # noqa: BLE001 - compaction must safely degrade
            logger.warning("Context summarization failed: %s", exc)
            self._emit_failure("exception", messages, exc)
            return ""
        if not isinstance(summary, str):
            self._emit_failure("non_string_summary", messages, None)
            return ""
        if not isinstance(self.summarizer, ProgressiveSummarizer):
            summary = " ".join(summary.split())
        if not summary:
            self._emit_failure("empty_summary", messages, None)
            return ""
        if not isinstance(self.summarizer, ProgressiveSummarizer) and len(summary) > self.max_summary_chars:
            summary = summary[: self.max_summary_chars].rstrip() + "…"
        return summary

    def _emit_failure(
        self, reason: str, messages: list[Message], exc: Exception | None
    ) -> None:
        """Publish ``context.summarization_failed`` if a bus is attached."""
        if self.event_bus is None:
            return
        payload: dict[str, Any] = {
            "manager": type(self).__name__,
            "reason": reason,
            "elided_messages": len(messages),
        }
        if exc is not None:
            payload["error"] = redact_secrets(f"{type(exc).__name__}: {exc}")
        self.event_bus.publish(Event(type=self.FAILURE_EVENT, payload=payload, source="context"))
