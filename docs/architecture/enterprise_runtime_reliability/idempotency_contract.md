# Idempotency contract (M4) — `agent/execution_idempotency.py`

## Side-effect classes
`READ_ONLY` | `IDEMPOTENT_WRITE` | `NON_IDEMPOTENT` | `UNKNOWN`, derived from
`Tool.risk_level` (read-only / write / destructive).

## Outcome registry
`ToolExecutionRegistry` (`InMemory`, `Sqlite`) keyed by the deterministic
`idempotency_key`:
- `record_attempt` (execution_id, side_effect_class);
- `record_outcome` (SUCCEEDED / FAILED / UNKNOWN);
- `should_execute(key)` → the single gate: a SUCCEEDED or UNKNOWN outcome
  never re-runs; a FAILED outcome re-runs only for read-only/idempotent-write;
  a NON_IDEMPOTENT/UNKNOWN side effect never auto-retries after any attempt.

## Loop wiring
`Agent`/`AsyncAgent` `_invoke_tool` consult the registry for write/destructive
tools (when a store is wired): a known-duplicate dispatch is skipped and the
recorded outcome is returned. An exception during execution records UNKNOWN
(the side effect may have happened).

## Guarantee
**At-least-once with known-duplicate prevention.** EXACTLY-ONCE for external
non-idempotent tools is never claimed.
