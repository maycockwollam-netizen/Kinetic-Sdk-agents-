# Evaluation report (M8, PR #191)

Method: the six engines + unified orchestrator were exercised on a local
harness (deterministic, no LLM, no network) and on the 41-test intelligence
suite. Metrics that require a real LLM or a production workload are marked
**NOT MEASURED** — no fabricated numbers.

## Measured on the local harness (8 representative scenario tasks, deterministic backend)

| Task | Orchestrator outcome |
|---|---|
| "Write a function that merges two sorted lists." | COMPLETED, understood |
| "Implement the endpoint but do not store any user data." | COMPLETED, understood (constraint detected) |
| "fix" | BLOCKED (ambiguous/too terse) |
| "Ship feature X. Feature X must not be shipped." | COMPLETED, contradiction problem surfaced |
| "Refactor the service into two modules and update the tests." | COMPLETED, understood |
| "Migrate the schema assuming the server is available." | COMPLETED, understood (assumption captured) |
| "Build a dashboard with charts and a login page." | COMPLETED, understood |
| "Ambiguous maybe someday" | BLOCKED (ambiguous) |

Totals: **6/8 COMPLETED, 2/8 BLOCKED** (both correctly blocked as
ambiguous/terse). Strategies selected: direct (6) — none reached DECOMPOSE
because no harness task exceeded the size threshold.

## Metric table

| Metric | Value |
|---|---|
| Goal Accuracy | 6/6 non-ambiguous tasks understood; 2 ambiguous correctly blocked (local harness) |
| Task Success Rate (orchestrator) | 6/8 (remaining 2 are correctly BLOCKED, not failed) |
| Planning Quality | goal brief feeds the planner (integration test asserts injection) — local |
| Decision Quality | regression: picks highest scoring; denies denied options; requires_approval class correct |
| Strategy Adaptation Rate | guard tested (oscillation refused); real adaptation NOT MEASURED (no LLM scenario) |
| Recovery Success Rate | NOT MEASURED (see #190 recovery tests for durable recovery) |
| Unnecessary Replanning Rate | 0 replans in the deterministic pipeline (no loop-triggered replanning yet) — local |
| Tool Call Efficiency | NOT MEASURED (no tool executions in this advisory layer) |
| Cost per Task | NOT MEASURED (no LLM calls; advisory layer is pure) |
| Task Latency | NOT MEASURED (deterministic micro; no production workload) |

## Behavioral scenario coverage (Part VIII.3, via tests)
Missing info → blocked + ASK_USER; contradictory → surfaced; time-out →
reflection STOP; verification fail → ADD_VERIFICATION; unexpected tool result →
retry; user clarification → ASK_USER; strategy oscillation → refused;
simple clear task → completes. Sync/async parity verified.

## Honest statement
These numbers measure the **advisory pipeline's determinism and correctness**,
not production effectiveness. Cost/latency/tool-efficiency and real
LLM-assisted adaptation are NOT MEASURED and are left for a follow-up with a
real backend.