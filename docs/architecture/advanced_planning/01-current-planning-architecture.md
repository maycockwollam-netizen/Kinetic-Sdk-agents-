# 01 — Current planning architecture (M0)

## Today
- `Agent._create_plan` → legacy `Plan` (optional); `TaskPlan` via opt-in
  `task_planner` (#189). Loop drives steps indirectly via tool-name matches
  (`mark_step_tool_result`) and completion policy.
- Dependencies: flat `depends_on` (F→S); readiness = all deps COMPLETED.
- Replanning: `ReplanningPolicy` (max_replans, deadline, cycle detection)
  resets ALL steps — no partial/affected-subtree replanning.
- No plan verification before execution (a plan is accepted as-is).
- #191 intelligence already feeds a goal brief into the conversation.

## Boundaries kept by PR #192
- Agent Core owns task lifecycle/execution/permission/recovery/session.
- The new planning engine is a **producer + verifier** of `TaskPlan`: it
  decomposes a goal, checks the graph, suggests parallel groups, checks
  constraints, optimises and verifies — returning a ready `TaskPlan` plus a
  verification report. It never executes and never bypasses runtime controls.
