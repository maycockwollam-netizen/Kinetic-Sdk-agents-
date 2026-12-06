"""Unified per-task execution trace.

:class:`ExecutionTrace` subscribes to an agent's public event bus and records
a structured, queryable timeline of one run: model/provider selection, mode,
every tool call (state, duration, redacted previews), retries, context
compactions, permission decisions and the usage/final result.

Rules:

* Only data the events already carry is stored — never raw tool input/output
  beyond the agent's own redacted previews, never internal reasoning and
  never secrets.
* The recorder is read-only with respect to the agent; it never mutates state.
* :class:`TraceStore` keeps recent traces in memory and can append them to a
  JSONL file for CLI queries across processes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kinetic_sdk.event.bus import EventBus


def _now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _redact_final(text: str | None, limit: int = 2000) -> str | None:
    if not text:
        return text
    return text if len(text) <= limit else text[:limit] + "…"


@dataclass
class TraceRecord:
    """One run's execution trace (JSON-serialisable, secret-free)."""

    run_id: str
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    model: str | None = None
    provider: str | None = None
    mode: str | None = None
    final_text: str | None = None
    error: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    retries: int = 0
    compactions: int = 0
    checkpoints: int = 0
    permission_decisions: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, float | int] = field(default_factory=dict)

    def _index_tools(self) -> dict[str, dict[str, Any]]:
        return {t["id"]: t for t in self.tools if t.get("id")}

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "model": self.model,
            "provider": self.provider,
            "mode": self.mode,
            "final_text": self.final_text,
            "error": self.error,
            "tools": self.tools,
            "retries": self.retries,
            "compactions": self.compactions,
            "checkpoints": self.checkpoints,
            "permission_decisions": self.permission_decisions,
            "usage": self.usage,
        }

    def summary(self) -> dict[str, Any]:
        failed = sum(1 for t in self.tools if t.get("state") == "failed")
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "model": self.model,
            "provider": self.provider,
            "tools": len(self.tools),
            "tools_failed": failed,
            "retries": self.retries,
            "compactions": self.compactions,
            "duration_seconds": self.duration_seconds,
            "usage": self.usage,
        }


class ExecutionTrace:
    """Bus subscriber collecting one run's trace into a :class:`TraceRecord`."""

    def __init__(self, bus: EventBus, *, max_tool_preview: int = 300) -> None:
        self.bus = bus
        self.max_tool_preview = max_tool_preview
        self.record = TraceRecord(run_id="")
        self._index: dict[str, dict[str, Any]] = {}
        self._started_epoch: float | None = None
        bus.subscribe("*", self._on_event)

    def detach(self) -> None:
        try:
            self.bus.unsubscribe("*", self._on_event)
        except (KeyError, ValueError):
            pass

    def _on_event(self, event: Any) -> None:
        handler = getattr(self, f"_on_{event.type.replace('.', '_')}", None)
        if handler is not None:
            handler(event)

    # --- lifecycle ----------------------------------------------------------

    def _on_agent_run_started(self, event: Any) -> None:
        payload = event.payload or {}
        self.record.run_id = str(payload.get("run_id") or event.source or "")
        self.record.started_at = _now()
        self._started_epoch = time.time()
        self.record.mode = str(payload.get("mode") or self.record.mode or "")

    def _on_agent_classified(self, event: Any) -> None:
        payload = event.payload or {}
        self.record.mode = str(payload.get("applied_mode") or payload.get("mode") or self.record.mode or "")

    def _on_agent_escalated(self, event: Any) -> None:
        payload = event.payload or {}
        self.record.mode = str(payload.get("to") or self.record.mode or "")

    def _on_agent_run_finished(self, event: Any) -> None:
        payload = event.payload or {}
        self._finish(final_text=str(payload.get("final_text") or ""))

    def _on_agent_cancelled(self, event: Any) -> None:
        self._finish(error="cancelled")

    def _on_agent_error(self, event: Any) -> None:
        payload = event.payload or {}
        self._finish(error=str(payload.get("error") or payload.get("exception") or "error"))

    def _finish(self, *, final_text: str | None = None, error: str | None = None) -> None:
        record = self.record
        record.finished_at = _now()
        if self._started_epoch is not None:
            record.duration_seconds = max(0.0, time.time() - self._started_epoch)
            self._started_epoch = None
        record.final_text = _redact_final(final_text)
        if error:
            record.error = error

    # --- tools --------------------------------------------------------------

    def _on_agent_tool_call_started(self, event: Any) -> None:
        payload = event.payload or {}
        tool_id = str(payload.get("id") or "")
        entry = {
            "id": tool_id,
            "name": str(payload.get("name", "?")),
            "state": "running",
            "input_preview": "",
            "output_preview": "",
            "duration_seconds": None,
        }
        self.record.tools.append(entry)
        self._index[tool_id] = entry

    def _on_agent_tool_call_finished(self, event: Any) -> None:
        payload = event.payload or {}
        entry = self._index.get(str(payload.get("id") or ""))
        if entry is None:
            return
        entry["state"] = "failed" if payload.get("is_error") else "completed"
        entry["output_preview"] = self._clip(payload.get("output_preview"))
        entry["duration_seconds"] = payload.get("duration_seconds")

    def _on_security_permission_denied(self, event: Any) -> None:
        payload = event.payload or {}
        self.record.permission_decisions.append(
            {
                "name": str(payload.get("name", "?")),
                "allowed": False,
                "reason": str(payload.get("reason", "denied")),
            }
        )

    def _on_agent_tool_retry(self, event: Any) -> None:
        self.record.retries += 1

    def _on_context_compacted(self, event: Any) -> None:
        self.record.compactions += 1

    def _on_agent_state_persist_failed(self, event: Any) -> None:
        pass  # not part of the trace contract (persistence failure, not a checkpoint event)

    def _on_llm_usage(self, event: Any) -> None:
        usage = (event.payload or {}).get("usage") or {}
        for key in ("input_tokens", "output_tokens", "cost_usd"):
            value = usage.get(key, 0)
            self.record.usage[key] = self.record.usage.get(key, 0) + _finite(value)

    def _clip(self, value: Any) -> str:
        text = str(value or "")
        return text if len(text) <= self.max_tool_preview else text[: self.max_tool_preview] + "…"


def _finite(value: Any) -> float:
    import math

    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number >= 0 else 0.0


class TraceStore:
    """Keeps recent traces in memory and can append them to a JSONL file."""

    def __init__(self, path: str | Path | None = None, *, max_entries: int = 200) -> None:
        self.path = Path(path) if path else None
        self._entries: dict[str, dict[str, Any]] = {}
        self._max_entries = max_entries

    def add(self, record: TraceRecord) -> None:
        payload = record.to_dict()
        self._entries[record.run_id] = payload
        if len(self._entries) > self._max_entries:
            oldest = next(iter(self._entries))
            self._entries.pop(oldest, None)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self._entries.get(run_id)

    def last(self) -> dict[str, Any] | None:
        if not self._entries:
            return None
        return next(reversed(list(self._entries.values())))

    @classmethod
    def read(cls, path: str | Path) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if not Path(path).exists():
            return entries
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries


def render_trace_markdown(payload: dict[str, Any]) -> str:
    """Render a trace payload for the TUI as concise Markdown."""
    lines = [
        f"**run:** `{payload.get('run_id', '-')}`",
        f"**mode:** {payload.get('mode') or '-'} · **model:** {payload.get('model') or '-'}"
        f" · **provider:** {payload.get('provider') or '-'}",
    ]
    duration = payload.get("duration_seconds")
    duration_text = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "-"
    usages = payload.get("usage") or {}
    lines.append(
        f"**duration:** {duration_text} · **tokens in/out:** "
        f"{usages.get('input_tokens', 0)}/{usages.get('output_tokens', 0)}"
        f" · **cost:** ${float(usages.get('cost_usd', 0.0)):.6f}"
    )
    tools = payload.get("tools") or []
    if tools:
        lines.append("")
        lines.append("**tool calls**")
        for tool in tools:
            state = tool.get("state", "?")
            dur = tool.get("duration_seconds")
            dur_text = f" ({dur:.1f}s)" if isinstance(dur, (int, float)) else ""
            lines.append(f"- `{tool.get('name', '?')}` [{state}]{dur_text}")
    if payload.get("permission_decisions"):
        lines.append("")
        lines.append(f"**permission denied:** {len(payload['permission_decisions'])}")
    if payload.get("compactions"):
        lines.append(f"**context compactions:** {payload.get('compactions')}")
    if payload.get("error"):
        lines.append("")
        lines.append(f"**error:** {payload['error']}")
    final = (payload.get("final_text") or "").strip()
    if final:
        lines.append("")
        lines.append("**final:**")
        lines.append(final[:600])
    return "\n".join(lines)