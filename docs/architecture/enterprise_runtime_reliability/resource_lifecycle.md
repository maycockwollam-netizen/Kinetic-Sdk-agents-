# Resource lifecycle (M6) — `agent/runtime.py`

## Ownership
`ReliabilityRuntime` owns journal + checkpoint store + ownership registry.
`Agent.close()` shuts down its tool thread pool (idempotent).
`SqliteJournal`/`SqliteCheckpointStore`/`SqliteToolExecutionRegistry` expose
`close()` for their connections.

## Shutdown (Part 8.2)
`ReliabilityRuntime.shutdown(owner_id, deadline)`:
1. flush the journal; 2. release leases (optional owner scope); 3. close the
journal; 4. close the checkpoint store; 5. mark closed (further use raises).
`deadline` bounds the best-effort wait (no worker threads are owned by the
facade, so it is effectively flush+close).

## Cancellation
The loop's existing cooperative cancellation is unchanged; the reliability
layer never swallows `CancelledError` (recovery taxonomy maps it to
CANCELLATION, not a provider failure).
