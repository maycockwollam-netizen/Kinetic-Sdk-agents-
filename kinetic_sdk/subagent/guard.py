"""Budget/breaker guard wrapping an agent's LLM client (Subagent Engine).

A guard charges every tool call the model REQUESTS to the shared
:class:`~kinetic_sdk.subagent.budget.SpawnBudget` and the per-agent
:class:`~kinetic_sdk.subagent.budget.RepetitionCircuitBreaker` — even a call
that the permission policy later denies costs the LLM turn. The raise happens
inside ``chat``/``chat_stream``, a path the agent loop re-raises rather than
converting to a ``ToolResult``, which is what makes the guardrails fail-fast.

Both the sync ``_GuardedLLMClient`` and the async ``_GuardedAsyncLLMClient``
live here so the two delegations share the same back-pressure rules. Message
and ``StreamEvent`` are typed as ``Any`` to avoid leaking ``llm.client``'s
internals into this module.
"""

from __future__ import annotations

import math
from typing import Any, AsyncIterator, Iterator

from kinetic_sdk.llm import AsyncLLMClient, LLMClient, LLMResponse
from kinetic_sdk.subagent.budget import RepetitionCircuitBreaker, SpawnBudget

#: Back-pressure limit on the shared tree budget. When a sub-agent has at most
#: this many tool calls left, the guard injects one "wrap up now" coaching turn
#: so the child lands a best-effort partial result instead of being hard
#: blocked by ``BudgetExceededError``.
BACK_PRESSURE_AT_REMAINING = 1
BACK_PRESSURE_INSTRUCTION = (
    "Very little tool budget remains for this task. Do NOT request any more "
    "tools. Stop now and give your best final answer (a partially complete "
    "answer is acceptable)."
)


def unwrap_guarded_client(client: LLMClient) -> LLMClient:
    """Strip guard layers from *client* so a client is never charged twice.

    Handles a :class:`_GuardedLLMClient` directly and any wrapper exposing an
    ``inner`` / ``_inner`` attribute whose innermost client is a guard (e.g.
    the pool's ``_SerializedLLMClient`` wrapping an already-guarded parent
    client). Used before wrapping a fresh guard so ``charge_root_tool_calls``
    + delegation don't double-count tool calls into the shared
    ``SpawnBudget``.
    """
    seen: set[int] = set()
    while True:
        if isinstance(client, _GuardedLLMClient):
            client = client.inner  # type: ignore[assignment]
            continue
        inner = getattr(client, "inner", None)
        if inner is None:
            inner = getattr(client, "_inner", None)
        if isinstance(inner, _GuardedLLMClient) and id(inner) not in seen:
            seen.add(id(inner))
            client = inner  # type: ignore[assignment]
            continue
        return client


class _GuardedLLMClient(LLMClient):
    """LLM client wrapper charging tool calls to the budget + breaker."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        budget: SpawnBudget,
        breaker: RepetitionCircuitBreaker,
        agent_id: str,
    ) -> None:
        self._inner = inner
        self._budget = budget
        self._breaker = breaker
        self._agent_id = agent_id
        self._back_pressure_sent = False
        # Plain attribute (not a property) so the guard stays assignment-
        # compatible with the writeable ``model`` attribute on LLMClient.
        self.model = getattr(inner, "model", "unknown")

    def _apply_back_pressure(self, messages: list[Any], tools: list[Any] | None) -> list[Any]:
        """Nudge the model to wrap up when the shared budget is nearly gone."""
        if tools is None or self._back_pressure_sent:
            return messages
        if self._budget.remaining > BACK_PRESSURE_AT_REMAINING:
            return messages
        self._back_pressure_sent = True
        return [*messages, {"role": "user", "content": BACK_PRESSURE_INSTRUCTION}]

    @property
    def inner(self) -> LLMClient:
        """The wrapped client (escape hatch for provider-specific access)."""
        return self._inner

    def chat(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        response = self._inner.chat(
            self._apply_back_pressure(messages, tools),
            tools=tools,
            system=system,
            **kwargs,
        )
        for call in response.tool_calls:
            self._budget.record_tool_call(self._agent_id, call.name)
            self._breaker.record(call.name, call.arguments)
        if response.usage:
            inp = response.usage.get("input_tokens", 0)
            out = response.usage.get("output_tokens", 0)
            if inp + out > 0:
                self._budget.record_token_usage(self._agent_id, inp + out)
            cost = response.usage.get("cost_usd")
            if (
                isinstance(cost, (int, float))
                and not isinstance(cost, bool)
                and math.isfinite(float(cost))
                and cost > 0
            ):
                self._budget.record_cost(self._agent_id, float(cost))
        return response

    def chat_stream(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        """Yield the inner stream and charge completed tool calls at ``done``."""
        for event in self._inner.chat_stream(
            self._apply_back_pressure(messages, tools),
            tools=tools,
            system=system,
            **kwargs,
        ):
            if event.type == "done" and isinstance(event.delta, LLMResponse):
                for call in event.delta.tool_calls:
                    self._budget.record_tool_call(self._agent_id, call.name)
                    self._breaker.record(call.name, call.arguments)
                if event.delta.usage:
                    inp = event.delta.usage.get("input_tokens", 0)
                    out = event.delta.usage.get("output_tokens", 0)
                    if inp + out > 0:
                        self._budget.record_token_usage(self._agent_id, inp + out)
                    cost = event.delta.usage.get("cost_usd")
                    if (
                        isinstance(cost, (int, float))
                        and not isinstance(cost, bool)
                        and math.isfinite(float(cost))
                        and cost > 0
                    ):
                        self._budget.record_cost(self._agent_id, float(cost))
            yield event


class _GuardedAsyncLLMClient(AsyncLLMClient):
    """Async LLM client wrapper charging tool calls to the budget + breaker."""

    def __init__(
        self,
        inner: AsyncLLMClient,
        *,
        budget: SpawnBudget,
        breaker: RepetitionCircuitBreaker,
        agent_id: str,
    ) -> None:
        self._inner = inner
        self._budget = budget
        self._breaker = breaker
        self._agent_id = agent_id
        self._back_pressure_sent = False
        self.model = getattr(inner, "model", "unknown")

    def _apply_back_pressure(self, messages: list[Any], tools: list[Any] | None) -> list[Any]:
        """Nudge the model to wrap up when the shared budget is nearly gone."""
        if tools is None or self._back_pressure_sent:
            return messages
        if self._budget.remaining > BACK_PRESSURE_AT_REMAINING:
            return messages
        self._back_pressure_sent = True
        return [*messages, {"role": "user", "content": BACK_PRESSURE_INSTRUCTION}]

    @property
    def inner(self) -> AsyncLLMClient:
        """The wrapped client (escape hatch + guard un-stacking)."""
        return self._inner

    async def chat(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        response = await self._inner.chat(
            self._apply_back_pressure(messages, tools),
            tools=tools,
            system=system,
            **kwargs,
        )
        for call in response.tool_calls:
            self._budget.record_tool_call(self._agent_id, call.name)
            self._breaker.record(call.name, call.arguments)
        if response.usage:
            inp = response.usage.get("input_tokens", 0)
            out = response.usage.get("output_tokens", 0)
            if inp + out > 0:
                self._budget.record_token_usage(self._agent_id, inp + out)
            cost = response.usage.get("cost_usd")
            if (
                isinstance(cost, (int, float))
                and not isinstance(cost, bool)
                and math.isfinite(float(cost))
                and cost > 0
            ):
                self._budget.record_cost(self._agent_id, float(cost))
        return response

    async def chat_stream(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Yield the inner stream and charge completed tool calls at ``done``."""
        async for event in self._inner.chat_stream(
            self._apply_back_pressure(messages, tools),
            tools=tools,
            system=system,
            **kwargs,
        ):
            if event.type == "done" and isinstance(event.delta, LLMResponse):
                for call in event.delta.tool_calls:
                    self._budget.record_tool_call(self._agent_id, call.name)
                    self._breaker.record(call.name, call.arguments)
                if event.delta.usage:
                    inp = event.delta.usage.get("input_tokens", 0)
                    out = event.delta.usage.get("output_tokens", 0)
                    if inp + out > 0:
                        self._budget.record_token_usage(self._agent_id, inp + out)
                    cost = event.delta.usage.get("cost_usd")
                    if (
                        isinstance(cost, (int, float))
                        and not isinstance(cost, bool)
                        and math.isfinite(float(cost))
                        and cost > 0
                    ):
                        self._budget.record_cost(self._agent_id, float(cost))
            yield event