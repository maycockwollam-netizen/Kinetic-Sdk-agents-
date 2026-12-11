# Runtime reliability architecture (overview)

```
ReliabilityRuntime ── owns ──► SqliteJournal (durable append)
   (facade)                │    SqliteCheckpointStore (atomic, integrity)
                           │    TaskOwnershipRegistry (TTL lease)
                           └─► recovery_decision(...) -> RESUMABLE /
                                NEEDS_RECONCILIATION / NEEDS_APPROVAL /
                                UNRECOVERABLE

Agent / AsyncAgent (opt-in)      Agent.restore_task_plan(plan)  -> resume
  + journal                      Agent.close()                  -> pool shutdown
  + checkpoint_store
  + tool_execution_registry (-> SqliteToolExecutionRegistry)
```

Boundaries:
- **Journal** records intent+outcome (append-only, redacted).
- **Checkpoint** holds plan+steps+runtime at safe boundaries.
- **Ownership** prevents duplicate/concurrent resume (single-process).
- **Idempotency** prevents known-duplicate side effects.
- **Recovery** reconstructs and *decides*, never guesses state.

Public API changes are additive and character-of-opt-in. See the sibling
design docs for each concern.
