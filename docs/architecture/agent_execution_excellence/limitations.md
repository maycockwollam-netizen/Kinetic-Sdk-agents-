# Limitations

- Advisory layer: no execution; effectiveness depends on caller wiring.
- Cost/deadline estimates are conservative heuristics.
- #192 planning integration is deferred (import-guarded hook) until #192 merges.
- Context budgeting uses char/estimator-based tokens (not exact).
- No multi-agent/async-true optimization beyond the advisory scheduling hints.
