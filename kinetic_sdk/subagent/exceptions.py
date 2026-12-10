"""Exceptions raised by the subagent package.

Every message names the sub-agent, agent id, or limit involved so the
caller (and the audit trail) can see exactly *what* failed — the same
convention the other packages follow.
"""

from __future__ import annotations


class SubagentError(RuntimeError):
    """Base class for sub-agent spawning/execution failures."""


class SubagentSpecError(ValueError):
    """A :class:`~kinetic_sdk.subagent.manifest.SubagentSpec` is invalid.

    Raised for a malformed ``name`` or an empty ``system_prompt``. The
    message names the offending field and value.
    """


class BudgetExceededError(SubagentError):
    """The shared :class:`~kinetic_sdk.subagent.budget.SpawnBudget` is spent.

    Raised the moment any agent in the spawned tree requests one tool call
    beyond ``max_total_tool_calls``. This is a *hard stop* for the agent
    whose turn is in flight — it propagates out of ``Agent.run()`` and is
    converted to an error ``ToolResult`` by the ``DelegateTool`` one level
    up, so a runaway tree is throttled instead of burning API budget.
    """


class RepetitionLimitError(SubagentError):
    """One agent repeated the exact same tool call too many times in a row.

    Raised by :class:`~kinetic_sdk.subagent.budget.RepetitionCircuitBreaker`
    when a single agent calls (same tool, same arguments) more than
    ``max_consecutive_repeats`` times consecutively — the classic signature
    of a stuck agent loop.
    """


class SubagentTimeoutError(SubagentError):
    """A sub-agent did not finish within its wall-clock time budget.

    Raised by :func:`~kinetic_sdk.subagent.delegation.run_subagent` /
    :func:`~kinetic_sdk.subagent.async_delegation.run_async_subagent` when
    the spawned agent takes longer than the caller's ``timeout`` seconds.
    The caller thread returns immediately; the abandoned sub-agent is
    signalled to cooperate via ``Agent.cancel()`` (a long in-flight LLM
    call or tool call cannot be force-killed — it keeps charging the shared
    budget until its own next boundary).
    """


# File-lock exceptions moved to the Workspace Engine (kinetic_sdk.workspace);
# re-exported here for backward compatibility. They no longer subclass
# SubagentError — locking is a workspace concern, not a subagent concern.
from kinetic_sdk.workspace import (  # noqa: E402, F401
    FileLockError,
    FileLockOwnershipError,
    FileLockTimeoutError,
)


class TokenExceededError(SubagentError):
    """The shared :class:`~kinetic_sdk.subagent.budget.SpawnBudget` token limit is spent.

    Raised the moment any agent in the spawned tree requests token usage that
    would exceed ``max_total_tokens``. This is a *hard stop* analogous to
    :class:`BudgetExceededError` but for token-based billing.
    """


class CostExceededError(SubagentError):
    """The shared :class:`~kinetic_sdk.subagent.budget.SpawnBudget` cost limit is spent.

    Raised the moment any agent in the spawned tree requests provider-reported
    usage that would exceed ``max_total_cost_usd``. A *hard stop* for
    dollar-based billing, analogous to :class:`TokenExceededError`.
    """
