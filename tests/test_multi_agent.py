"""Phase-2 multi-agent tests: unit per engine, orchestrator, security, parity."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.agent.multi_agent import (
    AgentIdentity,
    AgentRole,
    CollaborationContext,
    ConflictCause,
    ConflictResolution,
    ConflictResolutionPolicy,
    DelegationCoordinator,
    DelegationPolicy,
    DelegationState,
    FenceToken,
    InMemoryBus,
    MessageEnvelope,
    MessageType,
    MetricsReport,
    MultiAgentEvaluator,
    MultiAgentOrchestrator,
    SqliteBus,
    UnionResult,
    WorkerLifecycle,
    WorkerRegistry,
    collaboration_status,
    compare_vs_baseline,
    delegate_status,
    fence_current,
    make_fence_token,
    validate_envelope,
)


def _id(name): return AgentIdentity(name)


# ------------------------------------------------------- M1 collaboration


def test_collab_identity_stable_and_typed():
    ident = AgentIdentity("a", agent_type="specialist", role=AgentRole.SPECIALIST, capabilities=("git",))
    d = ident.to_dict()
    assert d["agent_id"] == "a" and d["role"] == "specialist" and "git" in d["capabilities"]


def test_collab_status_participant_success_does_not_imply_collab_success():
    from kinetic_sdk.agent.multi_agent.collaboration import ConflictDetection

    conflict = ConflictDetection(ConflictCause.CONFLICTING_CONCLUSIONS, ("a", "b"))
    assert collaboration_status([True, True], [conflict]) is UnionResult.BLOCKED
    assert collaboration_status([True, True], []) is UnionResult.COMPLETED
    assert collaboration_status([], []) is UnionResult.NOT_EVALUATED
    assert collaboration_status([True, False], []) is UnionResult.PARTIAL
    assert collaboration_status([False, False], []) is UnionResult.FAILED


def test_collab_conflict_resolution_precedence():
    policy = ConflictResolutionPolicy(ConflictResolution.PRECEDENT)
    assert policy.resolve(ConflictCause.CONFLICTING_CONCLUSIONS) is ConflictResolution.PRECEDENT


@pytest.mark.parametrize("dupes,missing,owners,coords,expected", [
    ({"x"}, set(), {}, set("c"), ConflictCause.DUPLICATE_WORK),
    (set(), {"e"}, {}, set("c"), ConflictCause.MISSING_EVIDENCE),
    (set(), set(), {"t": "a,b"}, set("c"), ConflictCause.CONFLICTING_OWNERSHIP),
])
def test_collab_detect_conflicts(dupes, missing, owners, coords, expected):
    c = CollaborationContext()
    found = c.detect_conflicts(duplicate_agent_ids=dupes, missing_evidence=missing,
                               owned_once=owners, coordinators=set(coords))
    assert any(f.cause is expected for f in found)


# ------------------------------------------------------- M2 delegation


def test_delegation_depth_policy():
    dc = DelegationCoordinator(DelegationPolicy(max_depth=2))
    assert dc.assign("t1", parent="c", child="a", requirement="r", depth=1, depth_tracker={"c": 1}).delegated
    assert dc.assign("t2", parent="c", child="b", requirement="r", depth=2, depth_tracker={"c": 2}).delegated is False


def test_delegation_no_self_and_circular():
    dc = DelegationCoordinator()
    assert dc.assign("t", parent="a", child="a", requirement="r", depth=1).delegated is False
    # child -> a -> c -> child is a cycle
    assert dc.has_cycle("child", "child", {"child": "a", "a": "c", "c": "child"}) is True


def test_delegation_aggregate():
    dc = DelegationCoordinator()
    dc.track(task_id="a", parent="p", child="c1", requirement="r", state=DelegationState.COMPLETED)
    dc.track(task_id="b", parent="p", child="c2", requirement="r", state=DelegationState.FAILED)
    assert dc.aggregate() is UnionResult.FAILED
    assert delegate_status([True, True]) is UnionResult.COMPLETED


def test_delegation_never_retries_unsafe_silently():
    # DelegationCoordinator has no retry API — failures must go through policy.
    assert not hasattr(DelegationCoordinator(), "retry")


# ------------------------------------------------------- M3 communication


def test_message_validation_rejects_sender_recipient_same():
    env = MessageEnvelope(sender="a", recipient="a", msg_type=MessageType.ERROR)
    assert validate_envelope(env)


def test_bus_at_most_once_duplicate_detection():
    bus = InMemoryBus()
    env = MessageEnvelope(sender="a", recipient="b", payload={"x": 1})
    assert bus.send(env)
    assert bus.send(env)  # duplicate send returns True (idempotent), not redelivered
    assert any(e[1] == "duplicate" for e in bus.sink.events)
    assert len(bus.receive("b")) == 1  # delivered once


def test_bus_expiry():
    import time

    bus = InMemoryBus()
    bus.send(MessageEnvelope(sender="a", recipient="b", expires_at=time.monotonic() - 1))
    assert bus.receive("b") == []


def test_bus_observability_events():
    bus = InMemoryBus()
    bus.send(MessageEnvelope(sender="a", recipient="b"))
    bus.receive("b")
    kinds = [e[1] for e in bus.sink.events]
    assert "sent" in kinds and "received" in kinds


def test_sqlite_bus_persistence(tmp_path):
    bus = SqliteBus(str(tmp_path / "msgs.sqlite"))
    bus.send(MessageEnvelope(sender="a", recipient="b", msg_type=MessageType.HEARTBEAT, payload={"x": 1}))
    got = bus.receive("b")
    assert got and got[0].msg_type is MessageType.HEARTBEAT
    bus.close()


# ------------------------------------------------------- M4 distributed runtime


def test_worker_lifecycle_valid_invalid_transitions():
    wr = WorkerRegistry()
    wr.register("w1", "t")
    assert wr.transition("w1", WorkerLifecycle.BUSY)
    assert wr.transition("w1", WorkerLifecycle.TERMINATED) is False  # BUSY -> TERMINATED invalid


def test_worker_registry_adopt_and_heartbeat():
    wr = WorkerRegistry()
    wr.register("w1", "t")
    wr.register("w2", "t")
    assert wr.adopt() == "w1"  # deterministic first
    assert wr.heartbeat("w1")


def test_lease_fencing_rejects_stale_writer():
    token = make_fence_token("w1")
    assert fence_current(token, token) is True
    assert fence_current(token, make_fence_token("w2")) is False


def test_fence_token_object():
    ft = FenceToken(version=3, holder="w1")
    assert ft.valid_for("w1") is True and ft.valid_for("w2") is False


# ------------------------------------------------------- M5 evaluation


def test_evaluation_metrics_honest():
    ev = MultiAgentEvaluator().evaluate(
        tasks_completed=3, tasks_total=4, collabs_completed=1, collabs_total=2,
        delegations_succeeded=2, delegations_total=2, messages_delivered=5, messages_total=6,
        duplicates=1, retries=2, workers_ready=1, workers_total=1, cost=10.0,
    )
    assert ev.task_success_rate == 0.75
    assert ev.message_delivery_failure_rate == pytest.approx(1 / 6)
    assert "task_success_rate" in ev.measured
    # unavailable metrics are NOT fabricated
    no_cost = MultiAgentEvaluator().evaluate(tasks_completed=1, tasks_total=1, collabs_completed=1, collabs_total=1,
                                             delegations_succeeded=1, delegations_total=1, messages_delivered=1,
                                             messages_total=1, duplicates=0, retries=0, workers_ready=1, workers_total=1)
    assert no_cost.cost_per_completed_task is None


def test_compare_vs_baseline_honest():
    single = MetricsReport(task_success_rate=0.5, cost_per_completed_task=1.0)
    multi = MetricsReport(task_success_rate=0.9, cost_per_completed_task=5.0)
    comp = compare_vs_baseline(single, multi)
    assert comp["task_success_rate"] == "multi_better"
    assert comp["cost_per_completed_task"] == "multi_worse"  # multi not assumed superior


# ------------------------------------------------------- M6 orchestrator + security


def test_orchestrator_graceful_with_no_engines():
    o = MultiAgentOrchestrator(collaborators=CollaborationContext(),
                               delegation=DelegationCoordinator(), bus=InMemoryBus(), workers=WorkerRegistry())
    res = o.run(objective="x", coordinator=_id("c"), participants=[])
    assert res.collaboration.status is UnionResult.NOT_EVALUATED


def test_orchestrator_full_collaboration():
    res = MultiAgentOrchestrator().run(objective="build", coordinator=_id("c"),
                                       participants=[_id("a"), _id("b")])
    assert res.collaboration.status is UnionResult.COMPLETED
    assert len(res.delegations) == 2


def test_security_no_escalation_no_execute():
    for cls in (DelegationCoordinator, WorkerRegistry, InMemoryBus, MultiAgentEvaluator, CollaborationContext):
        inst = cls()
        assert not hasattr(inst, "grant_permission")
        assert not hasattr(inst, "execute_tool")


def test_agent_opt_in_multi_agent_is_additive():
    from kinetic_sdk.agent import Agent
    from kinetic_sdk.security.policy import PermissivePolicy
    from kinetic_sdk.testing import MockLLMClient, MockTool, text_response

    plain = Agent(llm=MockLLMClient([text_response("ok")]), tools=[MockTool("work", result="ok")],
                  permission_policy=PermissivePolicy(), multi_agent=None)
    assert plain.run("t") == "ok"
    assert plain.multi_agent is None


def test_async_agent_opt_in_multi_agent_parity():
    async def _go():
        from kinetic_sdk.agent import AsyncAgent
        from kinetic_sdk.llm.client import LLMResponse
        from kinetic_sdk.security.policy import PermissivePolicy
        from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

        a = AsyncAgent(llm=AsyncMockLLMClient([LLMResponse(content="ok")]),
                       tools=[AsyncMockTool("work", result="ok")],
                       permission_policy=PermissivePolicy(), multi_agent=None)
        assert await a.run("t") == "ok"
        assert a.multi_agent is None

    asyncio.run(_go())