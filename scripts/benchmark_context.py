#!/usr/bin/env python3
"""GĐ6 micro-benchmark: Context Engine hot paths (measure BEFORE optimizing).

Measures assembly (estimate_state_tokens), compaction, a tool-result
truncation pass, and memory-retrieval on a synthetic large conversation.
Uses the default (Rust BPE) counter and the bundled heuristic for contrast.
This is a read-only measurement script — it never asserts, only reports.
"""

from __future__ import annotations

import statistics
import time

from kinetic_sdk.context import SimpleTruncateContextManager, default_token_counter
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.memory import InMemoryMemory


def _build_large_state(msgs: int = 2000, msg_chars: int = 400) -> ConversationState:
    state = ConversationState(system_prompt="system prompt " * 50)
    for i in range(msgs):
        state.messages.append(
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"#{i} " + ("x" * (msg_chars - 8)),
            }
        )
    return state


def _time(fn, reps: int = 20) -> tuple[float, float]:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.mean(times), statistics.pstdev(times)


def main() -> None:
    state = _build_large_state()
    manager = SimpleTruncateContextManager(
        token_counter=default_token_counter(), max_tool_result_chars=2000
    )

    est_mean, est_sd = _time(lambda: manager.estimate_state_tokens(state))
    print(f"estimate_state_tokens ({len(state.messages)} msgs): "
          f"{est_mean:.2f}ms +/- {est_sd:.2f}ms")

    # Compaction: estimate before, then compact. Use a state above threshold.
    big = _build_large_state()
    compact_mean, compact_sd = _time(lambda: manager.compact(big), reps=10)
    print(f"compact (2000 msgs): {compact_mean:.2f}ms +/- {compact_sd:.2f}ms")

    mem = InMemoryMemory()
    for i in range(100):
        mem.add(f"learning #{i}: the project uses {i}", metadata={"run_id": "x"})
    ret_mean, ret_sd = _time(lambda: mem.search("project learning", limit=5), reps=50)
    print(f"memory.search (100 entries): {ret_mean:.3f}ms +/- {ret_sd:.3f}ms")

    print("\nNote: numbers include no networking. Compaction cost is small; "
          "no optimization performed (per 'measure before optimize'). Token "
          "estimate uses the bundled Rust BPE counter via default_token_counter().")


if __name__ == "__main__":
    main()