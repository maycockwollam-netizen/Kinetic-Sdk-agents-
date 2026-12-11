# Security invariants (tested)

- No permission bypass: tool orchestration only suggests; permission stays in
  Agent Core.
- Unsafe side effects never auto-retried: RETRY only for Transient/RateLimit/
  Provider and never for permission-denied/non-idempotent/unknown outcomes.
- Cancellation/budget/deadline always propagate -> BLOCK (no run-on).
- BLOCKED verification never yields a false COMPLETE; CompletionPolicy gate.
- Retrieved context treated as untrusted data (no injection privilege).
