# 11 — Risk register (M0)

| ID | Sev | Finding | Fix (M) | Test |
|---|---|---|---|---|
| PR-1 | P1 | No hierarchy/depth control | M1 decomposer + max_depth | decomposition tests |
| PR-2 | P1 | No plan verification before execution | M6 verifier + readiness gates | verification tests |
| PR-3 | P1 | No parallel-group safety analysis | M3 eligibility | parallel tests |
| PR-4 | P1 | No constraint model (hard/soft) | M4 evaluator | constraint tests |
| PR-5 | P1 | No plan comparison/optimization explanation | M5 optimizer | optimize tests |
| PR-6 | P1 | Replanning resets everything (no partial) | M7 replanner | replan tests |
| PR-7 | P2 | Recovery lacks graph/plan version tie | plan_version metadata | restore-consistency test |
| PR-8 | P2 | No independent verification (planner owns truth) | M6 independent checks | readiness matrix |

Target: PR-1..PR-8 FIXED + TESTED. DEFERRED: LLM-assisted decomposition quality
scoring as the *only* signal (kept fail-open), multi-agent parallel execution.
