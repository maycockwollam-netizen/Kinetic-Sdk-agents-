# 10 — Evaluation strategy (M8)

- Behavior-driven scenario suite (>=20 scenarios, deterministic).
- Metrics measured locally: Decomposition Completeness, Goal Coverage,
  Dependency Correctness, Cycle Detection Accuracy, Plan Validity Rate,
  Constraint Satisfaction Rate, Parallelism Safety, Redundant Task Rate,
  Replanning Efficiency (partial replan size), Planning Latency (deterministic
  micro). Cost per Task / Execution Success Rate: NOT MEASURED (no LLM /
  production execution harness).
- Baseline and final use the same scenario set; no fabricated baselines; LLM
  self-evaluation is never the sole evidence.
