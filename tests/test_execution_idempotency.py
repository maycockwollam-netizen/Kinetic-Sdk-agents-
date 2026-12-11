"""M4/M7 idempotency tests: side-effect classification + outcome registry."""

from __future__ import annotations

from kinetic_sdk.agent import (
    ExecutionOutcome,
    InMemoryToolExecutionRegistry,
    SideEffectClass,
    SqliteToolExecutionRegistry,
)
from kinetic_sdk.agent.execution_idempotency import classify_side_effect
from kinetic_sdk.tool import Tool, ToolRiskLevel


class _Tool(Tool):
    name = "t"
    description = "d"
    parameters = {}

    def execute(self, **params):
        return params


def _tool(risk: ToolRiskLevel) -> Tool:
    tool = _Tool()
    tool.risk_level = risk
    return tool


def test_classify_side_effect_maps_risk_levels():
    assert classify_side_effect(_tool(ToolRiskLevel.READ_ONLY)) is SideEffectClass.READ_ONLY
    assert classify_side_effect(_tool(ToolRiskLevel.WRITE)) is SideEffectClass.IDEMPOTENT_WRITE
    assert classify_side_effect(_tool(ToolRiskLevel.DESTRUCTIVE)) is SideEffectClass.NON_IDEMPOTENT


def test_in_memory_registry_gates_read_idempotent_retry_after_failed():
    reg = InMemoryToolExecutionRegistry()
    assert reg.should_execute("k")
    reg.record_attempt("k", "e1", SideEffectClass.IDEMPOTENT_WRITE)
    reg.record_outcome("k", ExecutionOutcome.FAILED)
    # failed idempotent write may be retried
    assert reg.should_execute("k")


def test_in_memory_registry_never_reruns_succeeded_or_unknown():
    reg = InMemoryToolExecutionRegistry()
    for key, cls, outcome in [
        ("succ", SideEffectClass.IDEMPOTENT_WRITE, ExecutionOutcome.SUCCEEDED),
        ("unknown", SideEffectClass.IDEMPOTENT_WRITE, ExecutionOutcome.UNKNOWN),
        ("nonidem", SideEffectClass.NON_IDEMPOTENT, ExecutionOutcome.FAILED),
    ]:
        reg.record_attempt(key, "e", cls)
        reg.record_outcome(key, outcome)
        assert reg.should_execute(key) is False, key


def test_sqlite_registry_persists_across_reopen(tmp_path):
    p = tmp_path / "registry.sqlite"
    reg = SqliteToolExecutionRegistry(p)
    reg.record_attempt("k", "e1", SideEffectClass.NON_IDEMPOTENT)
    reg.record_outcome("k", ExecutionOutcome.SUCCEEDED)
    reg.close()
    reg2 = SqliteToolExecutionRegistry(p)
    assert reg2.outcome("k") is ExecutionOutcome.SUCCEEDED
    assert reg2.should_execute("k") is False
    reg2.close()