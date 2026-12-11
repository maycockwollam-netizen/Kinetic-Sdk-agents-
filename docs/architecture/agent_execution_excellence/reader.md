# Reader

## What each engine does / NOT responsible for
Adaptive: chooses how to continue given runtime feedback; does NOT execute, and
it never mutates policy/model from unverified feedback.
Verification: reports whether the task is really complete; does NOT mark the
Task Lifecycle COMPLETED (CompletionPolicy stays the gate).
Tool orchestration: suggests/explains the best tool per step; does NOT invoke
tools and never bypasses permission/idempotency/scheduler.
Context intelligence: prioritises/budgets/compresses/preserves context; does
NOT add a memory backend (reuses existing memory).

## Lifecycle / errors
Engines take an ExecutionContext and return Results/Reports; they are
deterministic; failures surface as structured decisions (BLOCK/REPLAN) with
reasons and evidence, never silent exceptions.

## Dependencies
kinetic_sdk.agent.task/recovery/execution_idempotency/verify + stdlib.

## Testing
tests/test_execution_excellence.py (unit + behavioral + sync/async parity).
