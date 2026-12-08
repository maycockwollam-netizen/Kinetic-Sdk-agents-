"""Execution-policy helpers shared by the sync and async agent loops.

Pure, runtime-agnostic decision logic for *how* a tool call is executed:
timeout resolution, transient-retry budget, circuit-breaker bookkeeping and
parallel thread-safety gating. No agent-loop state is held here — callers pass
in what the helpers need. This mirrors the ADR-0001 pattern: logic that is
byte-identical between ``Agent`` and ``AsyncAgent`` lives in ONE place and both
classes delegate to it.
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Iterable

from kinetic_sdk.tool.base import Tool, ToolExecutionPolicy, ToolResult

#: ``tool name -> (consecutive failures, open-until monotonic timestamp)``
CircuitBreakers = dict[str, tuple[int, float | None]]


def resolve_tool_timeout(
    policy: ToolExecutionPolicy | None, default_timeout: float | None
) -> float | None:
    """Per-tool timeout, falling back to the agent-wide default."""
    return (
        policy.timeout_seconds
        if policy and policy.timeout_seconds is not None
        else default_timeout
    )


def resolve_max_transient_retries(policy: ToolExecutionPolicy | None, default_max: int) -> int:
    """Per-tool transient-retry budget, falling back to the agent-wide default."""
    return (
        policy.max_transient_retries
        if policy and policy.max_transient_retries is not None
        else default_max
    )


def circuit_is_open(
    policy: ToolExecutionPolicy | None,
    breakers: CircuitBreakers,
    name: str,
    now: float | None = None,
) -> bool:
    """True while the circuit for ``name`` is open (exhausted its failure budget).

    An expired breaker is reset to ``(0, None)`` here, exactly as the inline
    logic did before the extraction.
    """
    if policy is None or policy.circuit_breaker_threshold is None:
        return False
    now = time.monotonic() if now is None else now
    failures, open_until = breakers.get(name, (0, None))
    if open_until is None:
        return False
    if now < open_until:
        return True
    breakers[name] = (0, None)
    return False


def record_circuit_result(
    policy: ToolExecutionPolicy | None,
    breakers: CircuitBreakers,
    name: str,
    result: ToolResult,
    now: float | None = None,
) -> None:
    """Update the failure ledger for ``name`` after a completed execution."""
    threshold = policy.circuit_breaker_threshold if policy else None
    if policy is None or threshold is None:
        return
    now = time.monotonic() if now is None else now
    if not result.is_error:
        breakers[name] = (0, None)
        return
    failures, _ = breakers.get(name, (0, None))
    failures += 1
    open_until = (
        now + policy.circuit_breaker_cooldown_seconds if failures >= threshold else None
    )
    breakers[name] = (failures, open_until)


def enforce_parallel_thread_safety(tools: Iterable[Tool]) -> None:
    """Gate parallel execution on the ``thread_safe`` contract.

    ``KINETIC_ENFORCE_THREAD_SAFE`` (warn|error, default warn) controls whether
    a tool that declares ``thread_safe=False`` under ``parallel_tool_execution``
    downgrades to a warning or raises. The message is the sync agent's original
    wording; the async clone previously carried a copy-pasted hint — unified
    here to the consistent text.
    """
    for tool in tools:
        if getattr(tool, "thread_safe", False):
            continue
        if os.environ.get("KINETIC_ENFORCE_THREAD_SAFE", "warn") == "error":
            raise RuntimeError(
                f"Tool {tool.name!r} has thread_safe=False but parallel_tool_execution=True. "
                "Either set thread_safe=True (if the tool has no mutable state), "
                "implement clone_for_subagent(), or run with parallel_tool_execution=False. "
                "Set KINETIC_ENFORCE_THREAD_SAFE=warn to downgrade to a warning."
            )
        warnings.warn(
            f"Tool {tool.name!r} has thread_safe=False but parallel_tool_execution=True. "
            "This may cause race conditions if the tool has mutable state. "
            "Set thread_safe=True, implement clone_for_subagent(), or use parallel_tool_execution=False. "
            "Set KINETIC_ENFORCE_THREAD_SAFE=error to make this a hard error.",
            RuntimeWarning,
            stacklevel=2,
        )