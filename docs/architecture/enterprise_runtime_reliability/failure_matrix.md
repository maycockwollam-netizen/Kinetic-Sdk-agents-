# Failure matrix (M7 validation evidence)

| Failure | Signal | Recovery | Test |
|---|---|---|---|
| Process kill mid-task | `os._exit` after checkpoint | `recovery_decision` RESUMABLE; steps preserved | `test_process_restart.py` |
| Interrupted tool execution | `tool.execution_started` open | NEEDS_RECONCILIATION (no blind retry) | `test_process_restart.py`, `test_reliability_stores.py` |
| Corrupt checkpoint JSON | load raises | `CheckpointCorruptionError` (abort) | `test_reliability_stores.py` |
| Tampered integrity hash | `_verify` mismatch | `CheckpointCorruptionError` | `test_reliability_stores.py` |
| Corrupt journal page | `quick_check` | `JournalStoreError` | `test_reliability_stores.py` |
| Concurrent journal append | serialised writer | contiguous sequences | `test_reliability_stores.py` |
| Duplicate tool dispatch | outcome registry | skipped, recorded outcome | `test_execution_idempotency.py` |
| Second worker resume | live lease | RuntimeError (busy) | `test_recovery_and_resume.py` |
| Shutdown then use | `_closed` | RuntimeError | `test_recovery_and_resume.py` |
