# Storage migrations

Backends are schema-versioned via `PRAGMA user_version`:
- `SqliteJournal._SCHEMA_VERSION = 1` — `journal` table + indexes; a file newer
  than supported is rejected (`JournalStoreError`).
- `SqliteCheckpointStore._SCHEMA_VERSION = 1` — `checkpoints` table.
- `SqliteToolExecutionRegistry._SCHEMA_VERSION = 1` — `tool_executions` table.

`_init_schema` applies idempotent DDL when `user_version < SCHEMA_VERSION`.
Explicit migrations are additive; no data is rewritten or deleted by default.
No rollback story is provided for user data — migration policy is opt-in and
documented at the store.
