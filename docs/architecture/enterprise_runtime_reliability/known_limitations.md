# Known limitations

- **Single process, single host.** Journal/checkpoint/ownership do not
  coordinate across processes or hosts. A production deploy must guarantee one
  live worker per task (or add a real distributed lease behind
  `TaskOwnershipRegistry`).
- **No exactly-once for external tools.** Non-idempotent tools are
  at-least-once with known-duplicate prevention; UNKNOWN outcomes always
  require reconciliation.
- **JSONL journal is single-writer only** (multi-process append unsafe);
  prefer `SqliteJournal` for multi-threaded or shared-dir usage.
- **Recovery is task-plan + conversation-scoped.** The full agent-loop runtime
  fields are checkpointed but resume of a *running* loop uses the
  pending-confirmation resume path; arbitrary mid-iteration algorithm state is
  not reconstructable beyond the last replay-valid boundary.
- **`SqliteCheckpointStore`/`SqliteJournal` hold a connection per instance**;
  hosts should `close()` on shutdown.
- **NOT BENCHMARKED** in this PR (no production workload; see performance
  section of the PR report).
