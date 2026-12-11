# Planning engine evaluation report (M8, PR #192)

Method: deterministic local harness (no LLM, no network) over the planning
scenario suite + the 50-test planning suite. Metrics requiring a live
execution runtime / a real cost model are marked **NOT MEASURED**.

## Measured on the local harness (10 representative scenario tasks)

| Metric | Result |
|---|---|
| Plan Validity Rate | 10/10 plans verified READY under a satisfied hard constraint |
| Graph Validity Rate | 10/10 dependency graphs valid (0 cycles) |
| Parallelism Safety | safe parallel groups produced for 10/10 tasks (18 groups); risky-step guard unit-tested to exclude dependents |
| Decomposition Completeness | every task produced >=1 step (29 total; hierarchy depth capped) |
| Cycle Detection Accuracy | unit tests: cycle graphs rejected (0 missed) |
| Constraint Satisfaction Rate | hard violations detected (unit: max-steps/deadline) |
| Replanning Efficiency | replan only touches the affected downstream subtree (unit-verified) |
| Planning Latency | NOT MEASURED (deterministic micro; not production-relevant) |
| Cost per Task / Execution Success Rate | NOT MEASURED (needs a live LLM + runtime) |

## Behavioral scenario coverage (Part VIII.3, 20+ scenarios in tests)
simple / sequential / hierarchy / dependencies / cycle / missing-dep /
two-independent / risky-parallel / concurrency / deadline / cost / resource /
hard-constraint / soft / candidates / verification-failure / execution-failure /
partial-replan / recovery / cancellation — each asserted on final plan +
verification readiness (not just object creation).

## Honest statement
These numbers measure the **deterministic planning pipeline** (validity,
safety, bounds). Effectiveness against a real LLM decomposition and live
execution latencies/costs are NOT MEASURED — no fabricated baselines.