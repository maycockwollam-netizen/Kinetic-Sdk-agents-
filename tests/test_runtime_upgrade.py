"""Tests for Phase 3.1/3.2/3.4 + Phase 4 + Phase 5 SDK modules."""

from __future__ import annotations

import json

import pytest

from kinetic_sdk.context.optimizer import (
    budget_allocations,
    compress_tool_outputs,
    dedupe_consecutive,
)
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.conversation.store import (
    ConversationStoreError,
    JsonFileConversationStore,
)
from kinetic_sdk.llm.retry_policy import (
    RetryBackoff,
    RetryDecision,
    is_transient,
    should_retry_tool,
    tool_is_idempotent,
)

# --- P3.1 retry policy ------------------------------------------------------

def test_backoff_is_bounded_and_jittered():
    policy = RetryBackoff(base_delay=1.0, max_delay=8.0, jitter=0.25)

    def _rng(lo, hi):
        return hi  # max jitter -> always the upper bound
    assert policy.delay(0, rng=_rng) == pytest.approx(1.0)
    assert policy.delay(3, rng=_rng) == pytest.approx(8.0)  # capped
    # strict backoff without jitter
    strict = RetryBackoff(base_delay=1.0, max_delay=32.0, jitter=0.0)
    assert strict.delay(2) == pytest.approx(4.0)


def test_backoff_rejects_bad_config():
    with pytest.raises(ValueError):
        RetryBackoff(base_delay=0)
    with pytest.raises(ValueError):
        RetryBackoff(base_delay=10, max_delay=5)


def test_should_retry_tool_rules():
    assert should_retry_tool(transient=True, idempotent=True, retries_used=0, max_retries=2) == RetryDecision(True, "transient and idempotent — retrying")
    assert should_retry_tool(transient=True, idempotent=False, retries_used=0, max_retries=2).retry is False
    assert should_retry_tool(transient=False, idempotent=True, retries_used=0, max_retries=2).retry is False
    assert should_retry_tool(transient=True, idempotent=True, retries_used=2, max_retries=2).retry is False


def test_is_transient_uses_existing_classifier():
    import litellm
    assert is_transient(litellm.RateLimitError(message="x", llm_provider="o", model="m"))
    assert not is_transient(litellm.AuthenticationError(message="x", llm_provider="o", model="m"))


def test_tool_idempotent_marker():
    class A:  # no idempotent -> default True
        pass

    class B:
        idempotent = False

    assert tool_is_idempotent(A()) is True
    assert tool_is_idempotent(B()) is False


# --- P3.2 store checksum -----------------------------------------------------

def test_store_checksum_roundtrip_and_tamper(tmp_path):
    store = JsonFileConversationStore(str(tmp_path / "c.json"))
    state = ConversationState(system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
    store.save(state)
    assert store.load().system_prompt == "sys"

    # tamper with the message content -> checksum mismatch on load
    payload = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    payload["state"]["messages"][0]["content"] = "tampered"
    (tmp_path / "c.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConversationStoreError, match="checksum"):
        store.load()


def test_store_loads_old_file_without_checksum(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps({"schema_version": 1, "state": {"system_prompt": None, "messages": [], "max_messages": None, "metadata": {}}}),
        encoding="utf-8",
    )
    store = JsonFileConversationStore(str(path))
    assert store.load() is not None


# --- P3.4 context optimizer --------------------------------------------------

def test_dedupe_consecutive_users():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "hi"},   # duplicate consecutive -> dropped
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "hi"},   # not adjacent -> kept
    ]
    out = dedupe_consecutive(msgs)
    assert len(out) == 3
    assert out[0] == msgs[0]
    assert out[1] == msgs[2]
    assert out[2] == msgs[3]


def test_compress_tool_outputs():
    msgs = [
        {"role": "tool", "content": "x" * 100},
        {"role": "assistant", "content": "short"},
    ]
    out = compress_tool_outputs(msgs, max_chars=20)
    assert len(out[0]["content"]) < 100  # shortened, with a truncation marker
    assert "[..." in out[0]["content"]
    # assistant unaffected
    assert out[1]["content"] == "short"


def test_budget_allocations_sum_and_cap():
    allocations = budget_allocations("a" * 1000, "b" * 100, "c" * 10, total_tokens=1000)
    assert allocations["0"] >= allocations["1"] >= allocations["2"]
    assert all(v <= 500 for v in allocations.values())  # capped at half


# --- P4 ToolRegistry ----------------------------------------------------------

def _mk_tool(name, *, idempotent=True, capabilities=(), requires=()):
    from kinetic_sdk.tool.base import Tool, ToolResult

    class _T(Tool):
        name = "placeholder"
        description = "placeholder"
        parameters = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}

        def execute(self, **kwargs):
            return ToolResult(output=f"{name}:{kwargs}")

    tool = _T()
    tool.name = name
    tool.description = f"tool {name}"
    tool.idempotent = idempotent
    tool.capabilities = set(capabilities)
    tool.requires = tuple(requires)
    return tool


def test_registry_register_get_and_duplicate():
    from kinetic_sdk.tool.registry import ToolRegistry, ToolRegistryError

    registry = ToolRegistry()
    registry.register(_mk_tool("a"))
    assert registry.registered_names() == ["a"]
    assert registry.get("a").name == "a"
    with pytest.raises(ToolRegistryError):
        registry.register(_mk_tool("a"))
    registry.register(_mk_tool("a"), replace=True)  # ok


def test_registry_validation_and_capabilities():
    from kinetic_sdk.tool.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(_mk_tool("a", capabilities={"read_only", "files"}))
    assert registry.capabilities("a") == frozenset({"read_only", "files"})
    assert registry.capability_list("read_only") == ["a"]
    assert registry.validate_input("a", {"a": 1}) == []
    assert registry.validate_input("a", {"a": "not-int"}) != []
    assert registry.is_idempotent("a") is True


def test_registry_solve_dependencies_and_cycle():
    from kinetic_sdk.tool.registry import ToolRegistry, ToolRegistryError

    registry = ToolRegistry()
    a = _mk_tool("a", requires=("b",))
    b = _mk_tool("b", requires=("c",))
    c = _mk_tool("c")
    registry.register(a)
    registry.register(b)
    registry.register(c)
    order = [t.name for t in registry.solve("a")]
    assert order == ["c", "b", "a"]
    # cycle
    bad = ToolRegistry()
    bad.register(_mk_tool("x", requires=("y",)))
    bad.register(_mk_tool("y", requires=("x",)))
    with pytest.raises(ToolRegistryError):
        bad.solve("x")


def test_registry_execute_with_timeout():
    import time

    from kinetic_sdk.tool.base import Tool, ToolResult
    from kinetic_sdk.tool.registry import ToolRegistry

    class _Slow(Tool):
        name = "slow"
        description = "slow"
        parameters = {"type": "object", "properties": {}}

        def execute(self, **kwargs):
            time.sleep(2)
            return ToolResult(output="done")

    registry = ToolRegistry()
    registry.register(_Slow())
    result = registry.execute_with_timeout("slow", {}, timeout=0.1)
    assert result.is_error
    assert "timed out" in result.error


# --- P5 MemoryManager --------------------------------------------------------

def test_memory_manager_scope_recall_ttl(tmp_path):
    from kinetic_sdk.memory import InMemoryMemory
    from kinetic_sdk.memory.manager import MemoryManager

    provider = InMemoryMemory()
    manager = MemoryManager(provider)
    manager.scoped(project="repoA").remember("the auth module uses JWT")
    manager.scoped(project="repoB").remember("the api uses OAuth")

    recalled = manager.scoped(project="repoA").recall("jwt auth", k=3)
    assert any("JWT" in e.text for e in recalled)
    assert all("repoA" in str(e.metadata.get("scope", {})) for e in recalled)
    # unrelated scope doesn't leak
    recalled_b = manager.scoped(project="repoB").recall("jwt", k=3)
    assert all("repoB" in str(e.metadata.get("scope", {})) for e in recalled_b)


def test_memory_manager_recall_filters_irrelevant():
    from kinetic_sdk.memory import InMemoryMemory
    from kinetic_sdk.memory.manager import MemoryManager

    provider = InMemoryMemory()
    manager = MemoryManager(provider)
    manager.remember("the build pipeline uses tox for packaging")
    manager.remember("completely unrelated pizza toppings discussion")
    recalled = manager.recall("build pipeline packaging", k=5)
    assert any("tox" in e.text for e in recalled)
    assert all("pizza" not in e.text for e in recalled)
