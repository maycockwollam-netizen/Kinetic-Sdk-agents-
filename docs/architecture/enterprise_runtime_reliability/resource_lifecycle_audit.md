# Resource lifecycle audit (M0) — workers, storage, shutdown

## 1. Current implementation (verified)

- `Agent._get_executor()`: lazily creates a `ThreadPoolExecutor(max_workers=8,
  thread_name_prefix="kinetic-tool")`; `_tool_slots` bounded semaphore (8).
  The pool is **never explicitly shut down** (R-1).
- `AsyncAgent`: no thread pool; native async tasks awaited within `run()`.
- Storage handles: `JsonFileJournal`/`JsonFileReplayStore`/conversation stores
  open/close per operation (no long-lived connection).
- `AgentServer` (`server/app.py`): `ThreadingHTTPServer`, cached per-session
  agents, `stop()` draining in-flight requests; no runtime-level drain.
- No runtime-level graceful-shutdown policy: stop-accepting → signal workers →
  drain → persist → release → close is absent (R-2).
- Async cancellation: `Agent.cancel()` was already reviewed in #189 —
  cooperative; `CancelledError` is treated as cancellation not provider error.

## 2. Findings

- **R-1 (P1) — executor thread pool never shut down; workers can leak on a
  long-lived agent.** *correction:* `Agent.close()`/finalizer that `shutdown`
  s the pool; runtime facade owns pool lifetime.
- **R-2 (P1) — no graceful-shutdown orchestration across journal/checkpoint/
  workers.** *correction:* `agent/runtime.py` `ReliabilityRuntime.shutdown()`
  (stop-accept, drain with deadline, flush journal, close stores).
- **R-3 (P2) — no journal flush-on-shutdown guarantee beyond per-append
  fsync.** *correction:* document + provide `flush()` on stores.
- **R-4 (P3) — no storage connection lifecycle management** (SQLite to be
  added must close its connection).