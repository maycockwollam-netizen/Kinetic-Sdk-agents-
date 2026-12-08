"""Runtime-agnostic orchestration helpers shared by Agent and AsyncAgent.

The sync and async agent loops are separate by design: sync uses threads and
blocking calls, async uses ``await``. Their orchestration *decisions*,
however, are identical — they merely live in two monoliths. This module is the
single source of truth for those shared, pure helpers (ADR-0001).

Rules for adding to this module:

* NO runtime coupling: nothing here may import ``asyncio``, ``threading``,
  or touch global mutable state. Sync/async-specific execution stays in the
  agent classes.
* Functions are pure and deterministic so they can be unit-tested directly
  and so a behaviour change is a change in ONE place, not two.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any

from kinetic_sdk.agent.budget import RunBudget, RunBudgetExceeded
from kinetic_sdk.agent.planning import Plan
from kinetic_sdk.context.injection import InjectionGuard
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.hooks.base import HookResult
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.tool.base import Tool, ToolResult, ToolRiskLevel
from kinetic_sdk.verify import VerificationEvidence


def assistant_content(response: LLMResponse) -> Any:
    """Build the assistant message ``content`` to store in history.

    Reproduces Anthropic's content-block shape so the history can be
    replayed to the model verbatim: text blocks + tool_use blocks.
    """
    blocks: list[dict[str, Any]] = []
    if response.content:
        blocks.append({"type": "text", "text": response.content})
    for call in response.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.arguments,
            }
        )
    return blocks if blocks else response.content


def format_tool_output(result: ToolResult) -> str:
    """Serialise a ToolResult to a string the model can read back."""
    if result.is_error:
        return json.dumps({"error": result.error})
    payload = result.output
    try:
        return json.dumps(payload) if not isinstance(payload, str) else payload
    except (TypeError, ValueError):
        return str(payload)


def tool_output_for_state(
    call: ToolCall,
    result: ToolResult,
    injection_guard: InjectionGuard | None,
) -> str:
    """Format and structurally fence external tool output before storage."""
    output = format_tool_output(result)
    if injection_guard is not None:
        return injection_guard.wrap(output, f"tool:{call.name}")
    return output


def preview(value: Any, limit: int = 200) -> str:
    """Truncate a value to a short string for event payloads/logs."""
    s = str(value)
    return s if len(s) <= limit else s[:limit] + "..."


def system_prompt_append(results: list[HookResult], plan: Plan | None) -> str | None:
    """Collect request-local system-prompt additions from LLM hooks + plan."""
    additions = [
        result.modified_context["system_prompt"]
        for result in results
        if isinstance(result, HookResult)
        and result.modified_context
        and isinstance(result.modified_context.get("system_prompt"), str)
        and result.modified_context["system_prompt"].strip()
    ]
    if plan is not None:
        additions.insert(0, plan.to_prompt())
    return "\n\n".join(additions) or None


def accepts_idempotency_key(tool: Tool) -> bool:
    """True when the tool's ``execute`` declares an ``idempotency_key``."""
    return "idempotency_key" in inspect.signature(tool.execute).parameters


def needs_idempotency_key(tool: Tool) -> bool:
    """Write/destructive tools should receive an idempotency key."""
    return tool.risk_level in {ToolRiskLevel.WRITE, ToolRiskLevel.DESTRUCTIVE}


def idempotency_key(tool: Tool, arguments: dict[str, Any], run_id: str | None) -> str:
    """Deterministic per-(tool, arguments, run) key for retry dedup."""
    payload = json.dumps(
        {
            "tool": tool.name,
            "arguments": arguments,
            "run_id": run_id,
        },
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def first_user_message(state: ConversationState) -> str | None:
    """Return the most recent user text message, if any (for re-runs)."""
    for msg in reversed(state.messages):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return msg["content"]
    return None


def budget_check(run_budget: RunBudget | None) -> tuple[dict[str, Any] | None, str | None]:
    """Check the run budget before an LLM call.

    Returns ``(details, stop_text)`` when the budget is exhausted (the caller
    emits ``agent.budget_exceeded`` with *details* and stops with *stop_text*),
    or ``(None, None)`` when the next call may proceed. The exception raised
    by :meth:`RunBudget.check` never escapes the loop.
    """
    if run_budget is None:
        return None, None
    try:
        run_budget.check()
        return None, None
    except RunBudgetExceeded as exc:
        return run_budget.details(), f"Run stopped: budget exceeded ({exc})."


def verification_problems(evidence: VerificationEvidence | None) -> list[str]:
    """Return which parts of the verification evidence are missing/weak.

    Mirrors :func:`kinetic_sdk.verify.models.VerificationEvidence.is_verified`.
    """
    if evidence is None:
        return ["missing verification evidence"]
    problems: list[str] = []
    if not evidence.changed_files:
        problems.append("changed_files is empty")
    if not evidence.commands_run:
        problems.append("commands_run is empty")
    passing = {"passed", "pass", "ok", "success", "green"}
    if not any(str(v).lower() in passing for v in evidence.test_results.values()):
        problems.append("no successful test result")
    return problems