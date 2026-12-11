# 02 — Planning engine design (M0)

```
Task + Goal(understanding) -> AdvancedDecomposer -> Hierarchy(tree)
  -> DependencyGraph(build+validate) -> ParallelPlanner(groups)
  -> ConstraintEvaluator(hard/soft) -> PlanOptimizer(candidates)
  -> PlanVerifier(readiness) -> READY TaskPlan -> Agent Core
Execution failure -> Replanner(partial, preserve completed) -> verify again
```
Pure, runtime-agnostic modules under `agent/planning_engine/`; deterministic
optimizer / verification; LLM-assist optional and fail-open.
