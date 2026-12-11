# Concurrency audit (M0) — ownership, control, scheduling

## 1. Current implementation (verified)

- `Agent._run_lock` (threading.Lock, non-blocking acquire → re-entrancy guard):
  one `run()` per **agent instance** at a time.
- `AsyncAgent._run_lock` (asyncio.Lock): same guarantee for the async twin.
- `server/app.py` `_session_locks`: serialises runs **per session** on the
  shared cached agent (different sessions run concurrently in-process).
- `Subagent` pools run child agents concurrently under a shared `SpawnBudget`
  (from earlier stages).
- `parallel_tool_execution` fans tool calls to a bounded `ThreadPoolExecutor`
  (max 8 slots; `_tool_slots` BoundedSemaphore).

## 2. Findings

- **R-1 (P1) — no per-task ownership / lease.**
  *file:* replay/checkpoint.py (`resume_from_confirmation`), server/app.py.
  *evidence:* nothing prevents two threads/processes resuming the same task
  id simultaneously; no stale-owner detection.
  *correction:* `agent/concurrency.py` `TaskOwnershipRegistry`
  (acquire/renew/release with TTL + owner id). In-process only; multi-process
  documented as single-owner-by-configuration.
- **R-2 (P1) — `InMemoryJournal.append` race (see journal_audit R-2).**
- **R-3 (P2) — same-task resume after completion/cancellation is undefined.
  *correction:* ownership + terminal-state check in the recovery workflow.
- **R-4 (P2) — no backpressure at the runtime level beyond the tool slots;
  the executor pool is never explicitly sized/shut down (see
  resource_lifecycle_audit R-1).**
- **R-5 (P3) — multi-process boundary:** single-process guarantee only;
  JSONL/SQLite backends are single-host. Document, do not claim more.

## 3. Ordering guarantees (Part 3.3)

- Within one store, `sequence` is contiguous per store (validated on load);
  ordering is per-store total order in the single-writer runtime.
- No cross-task ordering guarantee exists or is claimed.
- Multi-process append to one SQLite store: serialised by `BEGIN IMMEDIATE`
  (to be implemented); JSONL multi-process is **not** safe and will be
  documented as single-writer only.