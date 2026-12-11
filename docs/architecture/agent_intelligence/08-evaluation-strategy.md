# 08 — Evaluation strategy (M0 design)

## Approach
Behavior-driven: run real orchestrator flows against scripted
`IntelligenceBackend`s (deterministic, no network) and assert on outcomes and
traces, then wire the real loop to run the same scenarios. Metrics are measured
before/after integration on the SAME scenario set; no fabricated baselines.

## Metrics (Part X)
| Metric | Source |
|---|---|
| Goal Accuracy | orchestrator goal-understanding correctness on crafted tasks |
| Task Success Rate | final `Status.COMPLETED` on the scenario suite |
| Planning Quality | goal brief informs planner (plan.steps non-empty & aligned) |
| Decision Quality | chosen option matches expected under criteria |
| Strategy Adaptation Rate | strategy transition on induced failures |
| Recovery Success Rate | recovery path on #190 workflow |
| Unnecessary Replanning Rate | replans counted, expected zero on clean tasks |
| Tool Call Efficiency | tool calls across scenario suite |
| Cost per Task | token/cost via `UsageAccumulator` (when measurable) |
| Task Latency | wall-clock (informational only) |

NOT MEASURED is used wherever the harness cannot produce trustworthy numbers
(no invented numbers).

## Tests per M8
- Unit per engine: validation, state transitions, empty/missing/contradictory
  evidence, budget exhaustion, cancellation, serialization, error handling.
- Integration: goal→reasoning→decision→strategy→planning; execution failure→
  reflection→correction→replanning; uncertainty→strategy adjustment;
  verification→completion.
- Behavioral: the 15 scenarios from Part X, run through the orchestrator.
- Regression: full existing suite (Agent Core, task lifecycle, journal,
  recovery, LLM, routing, governance, observability, evaluation, tools,
  subagents).
- Sync/async parity: same behavior suite on `Agent` and `AsyncAgent` for the
  integrated seam.