# Concurrency model (M5) — `agent/concurrency.py`

## Ownership
`TaskOwnershipRegistry` (thread-safe, in-process): acquire / renew / release /
stale-detection with `time.monotonic()` TTL leases. At most one live owner per
task; only the owner may renew/release; a non-owner release is a no-op.

## Guarantees
- Single process, single host.
- Journal `SqliteJournal` serialises writers with `BEGIN IMMEDIATE` (one
  database file); `InMemoryJournal` uses a lock.
- Different processes are NOT supported for journal/checkpoint coordination
  (documented limitation). Multi-host coordination is out of scope (Part 15).

## Ordering / fairness
No global lock around the whole runtime; lock scope is per resource (journal
write lock, checkpoint row lock, ownership registry lock).
