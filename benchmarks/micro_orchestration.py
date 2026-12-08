"""Micro-benchmark for the agent orchestration layer.

Measures (all with mocked LLM, no network):
- startup: construct Agent / AsyncAgent
- loop: run a 5-tool-call turn + final answer end-to-end (sync & async)
- parallel speedup: one batch of 8 independent tools, sequential vs parallel

Run from the repo root:  python benchmarks/micro_orchestration.py
Best-of-N timings; output is JSON on stdout for easy diffing.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from typing import Any

from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool


def _tool_calls(n: int) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(id=f"c{i}", name="work", arguments={"n": i}) for i in range(n)]
    )


def _best_of(fn: Any, n: int = 3) -> float:
    timings = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - start)
    return min(timings)


def measure_sync_loop(tool_count: int = 5, repeat: int = 3) -> float:
    def run() -> None:
        tool = MockTool("work", result="ok")
        agent = Agent(
            llm=MockLLMClient([_tool_calls(tool_count), text_response("done")]),
            tools=[tool],
            permission_policy=PermissivePolicy(),
        )
        agent.run("bench")

    return _best_of(run, repeat)


def measure_async_loop(tool_count: int = 5, repeat: int = 3) -> float:
    async def run() -> None:
        tool = AsyncMockTool("work", result="ok")
        agent = AsyncAgent(
            llm=AsyncMockLLMClient([_tool_calls(tool_count), text_response("done")]),
            tools=[tool],
            permission_policy=PermissivePolicy(),
        )
        await agent.run("bench")

    def sync_wrap() -> None:
        asyncio.run(run())

    return _best_of(sync_wrap, repeat)


def measure_parallel_speedup(batch: int = 8, repeat: int = 3) -> dict[str, float]:
    def build(parallel: bool) -> Agent:
        tool = MockTool("work", handler=lambda **p: time.sleep(0.02) or "ok")
        return Agent(
            llm=MockLLMClient([_tool_calls(batch), text_response("done")]),
            tools=[tool],
            permission_policy=PermissivePolicy(),
            parallel_tool_execution=parallel,
        )

    def run_seq() -> None:
        build(False).run("bench")

    def run_par() -> None:
        build(True).run("bench")

    seq = _best_of(run_seq, repeat)
    par = _best_of(run_par, repeat)
    speedup = seq / par if par > 0 else 0.0
    return {"sequential_s": round(seq, 5), "parallel_s": round(par, 5), "speedup": round(speedup, 2)}


def main() -> None:
    result: dict[str, Any] = {
        "sync_loop_5_tools_s": round(measure_sync_loop(), 5),
        "async_loop_5_tools_s": round(measure_async_loop(), 5),
        "parallel": measure_parallel_speedup(),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()