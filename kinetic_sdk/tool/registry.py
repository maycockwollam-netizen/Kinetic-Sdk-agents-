"""Central tool registry: capabilities, dependencies, validation and audit.

This layer *organises and guards* tools; actual execution stays in the Agent
core (the TUI never executes tools here). A registry can build a validated
tool list for :class:`~kinetic_sdk.agent.agent.Agent`, surface capability
metadata for UIs/routing, and run safety checks (schema, per-tool policy,
idempotency, health) before a call is dispatched.

No capability is guessed: a tool only advertises what it declares via
``tool.capabilities`` / ``tool.requires`` / ``tool.idempotent``.
"""

from __future__ import annotations

import concurrent.futures
from typing import Any, Callable

from kinetic_sdk.llm.retry_policy import tool_is_idempotent
from kinetic_sdk.security.policy import PermissionDecision, PermissionPolicy
from kinetic_sdk.tool.base import Tool, ToolResult
from kinetic_sdk.tool.validation import validate_tool_input


class ToolRegistryError(Exception):
    """Raised for unknown tools, missing dependencies or cycles."""


class ToolRegistry:
    def __init__(
        self,
        *,
        validate_inputs: bool = True,
        audit: Callable[[str, str, Any], None] | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.validate_inputs = validate_inputs
        self.audit = audit

    # --- registration -------------------------------------------------------

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        name = str(tool.name)
        if name in self._tools and not replace:
            raise ToolRegistryError(f"tool {name!r} is already registered")
        self._tools[name] = tool

    def registered_names(self) -> list[str]:
        return sorted(self._tools)

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolRegistryError(f"unknown tool {name!r}") from None

    # --- dependencies -------------------------------------------------------

    def solve(self, name: str, _stack: tuple[str, ...] = ()) -> list[Tool]:
        """Return *name* plus its declared dependencies in run order.

        Cycles are rejected (a tool depending on itself, directly or not,
        cannot be resolved deterministically).
        """
        tool = self.get(name)
        if name in _stack:
            chain = " -> ".join((*_stack, name))
            raise ToolRegistryError(f"tool dependency cycle: {chain}")
        ordered: list[Tool] = []
        seen: set[str] = set()
        for dep in getattr(tool, "requires", ()):
            dep_name = str(dep)
            if dep_name == name:
                raise ToolRegistryError(f"tool {name!r} requires itself")
            for dependency in self.solve(dep_name, (*_stack, name)):
                if dependency.name not in seen:
                    ordered.append(dependency)
                    seen.add(str(dependency.name))
        if name not in seen:
            ordered.append(tool)
        return ordered

    # --- discovery ----------------------------------------------------------

    def capabilities(self, name: str) -> frozenset[str]:
        """Declared capabilities; never inferred or fabricated."""
        capabilities = getattr(self.get(name), "capabilities", None)
        return frozenset(str(c) for c in capabilities) if capabilities else frozenset()

    def capability_list(self, capability: str) -> list[str]:
        return [n for n in self.registered_names() if capability in self.capabilities(n)]

    def is_idempotent(self, name: str) -> bool:
        return tool_is_idempotent(self.get(name))

    # --- guards -------------------------------------------------------------

    def validate_input(self, name: str, arguments: dict[str, Any]) -> list[str]:
        tool = self.get(name)
        if not self.validate_inputs:
            return []
        try:
            return validate_tool_input(tool.parameters, arguments)
        except Exception as exc:  # noqa: BLE001 - validation must never raise
            return [f"validation error: {exc}"]

    def check_policy(
        self, name: str, arguments: dict[str, Any], policy: PermissionPolicy | None
    ) -> PermissionDecision:
        if policy is None:
            return PermissionDecision(allowed=True, reason="no policy configured")
        return policy.check(name, arguments)

    def health(self, name: str, **kwargs: Any) -> tuple[bool, str]:
        tool = self.get(name)
        check = getattr(tool, "health_check", None)
        if check is None:
            return True, "no health_check declared"
        try:
            result = check(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface the failure truthfully
            return False, str(exc)
        if isinstance(result, tuple) and len(result) == 2:
            return bool(result[0]), str(result[1])
        return bool(result), ""

    # --- execution (helper; Agent core remains the executor) ---------------

    def execute_with_timeout(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> ToolResult:
        """Run one tool honouring schema validation and an optional timeout.

        This is an explicit opt-in helper for hosts that run tools outside the
        Agent loop; the Agent loop calls ``tool.execute`` itself.
        """
        tool = self.get(name)
        errors = self.validate_input(name, arguments)
        if errors:
            return ToolResult(error=f"invalid arguments: {'; '.join(errors)}")
        if timeout is None:
            return tool.execute(**arguments)
        own_executor = executor is None
        pool = executor or concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(tool.execute, **arguments)
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            return ToolResult(error=f"tool {name!r} timed out after {timeout}s")
        except Exception as exc:  # noqa: BLE001 - tool failures become results
            return ToolResult(error=str(exc))
        finally:
            if own_executor:
                pool.shutdown(wait=False)

    # --- audit --------------------------------------------------------------

    def _audit(self, event: str, name: str, detail: Any = None) -> None:
        if self.audit is not None:
            self.audit(event, name, detail)