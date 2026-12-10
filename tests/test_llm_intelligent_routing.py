"""Intelligent Model Routing Engine tests (PR #185).

Deterministic fake providers / catalog / health; no network, no API keys.
"""

from __future__ import annotations

import pytest

from kinetic_sdk.llm.provider import (
    ModelCatalog,
    ModelInfo,
    ProviderRegistry,
    default_registry,
)
from kinetic_sdk.llm.provider.adapters.openai_compatible import OpenAICompatibleClient
from kinetic_sdk.llm.provider.conformance import FakeOpenAIServer
from kinetic_sdk.llm.resilience import (
    ProviderHealthTracker,
    ProviderKey,
    ResilientLLMClient,
)
from kinetic_sdk.llm.routing import (
    CapabilityMatchStatus,
    IntelligentRouter,
    NoSuitableModelError,
    RequestAnalyzer,
    RouterRequestError,
    RoutingDecision,
    discover,
    match_matrix,
    policy_by_name,
    required_met,
    score_candidates,
)


def _reg_and_cat() -> tuple[ProviderRegistry, ModelCatalog]:
    reg = default_registry()
    cat = ModelCatalog()
    cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o",
                      context_window=128000, max_output_tokens=8192,
                      supports_tool_calling=True, supports_streaming=True, supports_vision=True,
                      pricing={"input_price": 5.0, "output_price": 15.0}))
    cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o-mini",
                      context_window=128000, max_output_tokens=16384,
                      supports_tool_calling=True, supports_streaming=True,
                      pricing={"input_price": 0.15, "output_price": 0.6}))
    cat.add(ModelInfo(provider_id="litellm", model="openai/gpt-4o-mini",
                      context_window=128000, max_output_tokens=16384,
                      supports_tool_calling=True, supports_streaming=True,
                      pricing={"input_price": 0.3, "output_price": 0.6}))
    return reg, cat


def _router(**kw) -> IntelligentRouter:
    reg, cat = _reg_and_cat()
    return IntelligentRouter(reg, cat, **kw)


# --------------------------------------------------------------------------- #
# Requirement analysis
# --------------------------------------------------------------------------- #


def test_requirements_required_vs_preferred() -> None:
    req = RequestAnalyzer.from_spec({
        "tool_calling": True, "vision": False, "streaming": True,
        "min_context_window": 32000, "max_output_tokens": 4096,
    })
    assert req.required_capabilities == frozenset({"tool_calling", "streaming"})
    # Boolean False now means EXPLICITLY FORBIDDEN (never "preferred"): a model
    # declaring vision is filtered out rather than rewarded for it.
    assert req.forbidden_capabilities == frozenset({"vision"})
    assert req.preferred_capabilities == frozenset()
    assert req.min_context_window == 32000


def test_requirements_explicit_and_invalid() -> None:
    req = RequestAnalyzer.from_spec({"explicit_provider": "openai_compatible", "explicit_model": "gpt-4o"})
    assert req.has_explicit_target
    with pytest.raises(RouterRequestError):
        RequestAnalyzer.from_spec({"min_context_window": -1})
    with pytest.raises(RouterRequestError):
        RequestAnalyzer.from_spec({"unknown_key": 1})
    with pytest.raises(RouterRequestError):
        RequestAnalyzer.from_spec({"latency": "blazing"})


# --------------------------------------------------------------------------- #
# Capability matching
# --------------------------------------------------------------------------- #


def _caps(**kw):
    from kinetic_sdk.llm.capabilities import LLMModelCapabilities
    return LLMModelCapabilities(**kw)


def test_match_matrix_classifications() -> None:
    req = RequestAnalyzer.from_spec({"tool_calling": True, "vision": True, "streaming": False})
    # Boolean False is now EXPLICITLY FORBIDDEN (a separate concern), so it is
    # NOT part of the capability matrix.
    assert "streaming" in req.forbidden_capabilities
    caps = _caps(supports_tool_calling=True, supports_streaming=True, supports_vision=False)
    matrix = match_matrix(req, caps)
    by = {m.capability: m.status for m in matrix}
    assert by["tool_calling"] is CapabilityMatchStatus.MATCH  # required + supported
    assert by["vision"] is CapabilityMatchStatus.NO_MATCH     # required + unsupported
    assert "streaming" not in by  # forbidden, not evaluated as match/preference
    # A required capability that does not match must fail the whole matrix.
    assert required_met(matrix) is False
    relaxed = [m for m in matrix if m.capability != "vision"]
    assert required_met(relaxed) is True


def test_unknown_capability_is_never_required_match() -> None:
    req = RequestAnalyzer.from_spec({"vision": True})
    matrix = match_matrix(req, None)  # no capability metadata at all
    assert [m for m in matrix if m.required][0].status is CapabilityMatchStatus.UNKNOWN
    assert required_met(matrix) is False


# --------------------------------------------------------------------------- #
# Discovery / filtering
# --------------------------------------------------------------------------- #


def test_discovery_lists_and_filters() -> None:
    req = RequestAnalyzer.from_spec({"tool_calling": True, "streaming": True})
    qualified, rejected = discover(req, *_reg_and_cat())
    assert len(qualified) == 3
    # unknown required capability excludes
    req2 = RequestAnalyzer.from_spec({"vision": True, "tool_calling": True})
    qualified2, rejected2 = discover(req2, *_reg_and_cat())
    assert [ (c.provider_id, c.model) for c in qualified2 ] == [("openai_compatible", "gpt-4o")]
    assert any("vision" in r.reason for r in rejected2)


def test_min_context_filters() -> None:
    req = RequestAnalyzer.from_spec({"tool_calling": True, "min_context_window": 200000})
    qualified, rejected = discover(req, *_reg_and_cat())
    assert qualified == []  # all models are 128k
    assert rejected and "context" in rejected[0].reason


def test_empty_catalog_no_candidates() -> None:
    reg = default_registry()
    cat = ModelCatalog()
    router = IntelligentRouter(reg, cat)
    dec = router.route(RequestAnalyzer.from_spec({"tool_calling": True}))
    assert dec.selected is False
    assert dec.selection_error


def test_unregistered_provider_explicit_rejected() -> None:
    req = RequestAnalyzer.from_spec({"explicit_provider": "nope", "explicit_model": "x"})
    qualified, rejected = discover(req, *_reg_and_cat())
    assert qualified == []
    assert any("not registered" in r.reason for r in rejected)


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #


def test_lowest_cost_policy_picks_cheapest() -> None:
    dec = _router(policy=policy_by_name("lowest_cost")).route(
        RequestAnalyzer.from_spec({"tool_calling": True}))
    assert dec.selected_model == "gpt-4o-mini"


def test_capability_first_prefers_broadest_match() -> None:
    # gpt-4o (vision) has more capability coverage when vision is preferred.
    dec = _router(policy=policy_by_name("capability_first")).route(
        RequestAnalyzer.from_spec({"tool_calling": True, "vision": True, "streaming": True}))
    assert dec.selected_model == "gpt-4o"


def test_balanced_and_explicit() -> None:
    dec = _router(policy=policy_by_name("balanced")).route(
        RequestAnalyzer.from_spec({"tool_calling": True, "streaming": True}))
    assert dec.selected is True
    dec_exp = _router(policy=policy_by_name("explicit_model")).route(
        RequestAnalyzer.from_spec({"explicit_provider": "openai_compatible", "explicit_model": "gpt-4o",
                                   "tool_calling": True}))
    assert dec_exp.selected_model == "gpt-4o"


def test_explicit_no_hidden_fallback_on_rejected_target() -> None:
    # gpt-4o-mini lacks vision; requesting vision + explicit it => must fail,
    # never silently pick another model.
    dec = _router(policy=policy_by_name("explicit_model")).route(
        RequestAnalyzer.from_spec({"explicit_model": "gpt-4o-mini", "vision": True, "tool_calling": True}))
    assert dec.selected is False
    assert dec.selection_error is not None
    assert any("vision" in r[2] for r in dec.rejected)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def test_scoring_breakdown_and_missing_data() -> None:
    reg, cat = _reg_and_cat()
    req = RequestAnalyzer.from_spec({"tool_calling": True})
    qualified, _ = discover(req, reg, cat)
    scores = score_candidates(qualified, req)
    assert all(s.capability == 1.0 for s in scores.values())  # all required met
    # No health data -> reliability/latency dimensions absent (None), not 0.
    for b in scores.values():
        assert b.latency is None
        assert b.reliability is None
    # Cost is known for all -> present.
    assert all(b.cost is not None for b in scores.values())


def test_deterministic_selection() -> None:
    a = _router().route(RequestAnalyzer.from_spec({"tool_calling": True}))
    b = _router().route(RequestAnalyzer.from_spec({"tool_calling": True}))
    assert (a.selected_provider, a.selected_model) == (b.selected_provider, b.selected_model)


# --------------------------------------------------------------------------- #
# Reliability integration
# --------------------------------------------------------------------------- #


def test_circuit_open_excludes_candidate() -> None:
    router = _router(circuit_state=lambda pid, model: "open" if model == "gpt-4o" else "closed")
    dec = router.route(RequestAnalyzer.from_spec({"tool_calling": True}))
    assert dec.selected_model != "gpt-4o"  # excluded by an OPEN circuit
    assert any("circuit" in r[2] for r in dec.rejected)


def test_health_signals_influence_reliability_first() -> None:
    health = ProviderHealthTracker()
    # gpt-4o-mini: 10/11 = 0.91; gpt-4o: 5/8 = 0.625 -> reliability_first
    # must pick gpt-4o-mini.
    health.get(ProviderKey(provider="openai_compatible", model="gpt-4o-mini")).record(success=False)
    for _ in range(10):
        health.get(ProviderKey(provider="openai_compatible", model="gpt-4o-mini")).record(success=True)
    health.get(ProviderKey(provider="openai_compatible", model="gpt-4o")).record(success=False)
    for _ in range(5):
        health.get(ProviderKey(provider="openai_compatible", model="gpt-4o")).record(success=True)
    for _ in range(3):
        health.get(ProviderKey(provider="openai_compatible", model="gpt-4o")).record(success=False)
    for _ in range(2):
        health.get(ProviderKey(provider="openai_compatible", model="gpt-4o")).record(success=True)
    router = _router(policy=policy_by_name("reliability_first"), health=health)
    dec = router.route(RequestAnalyzer.from_spec({"tool_calling": True}))
    assert dec.selected_model == "gpt-4o-mini"  # 10/11 vs 5/8


def test_health_below_min_samples_is_ignored() -> None:
    health = ProviderHealthTracker()
    # Only one result recorded -> below MIN_RELIABILITY_SAMPLES (3).
    health.get(ProviderKey(provider="openai_compatible", model="gpt-4o-mini")).record(success=False)
    router = _router(policy=policy_by_name("reliability_first"), health=health)
    dec = router.route(RequestAnalyzer.from_spec({"tool_calling": True}))
    assert dec.selected is True  # still selects; reliability simply unused


# --------------------------------------------------------------------------- #
# Execution integration (delegation to reliability layer)
# --------------------------------------------------------------------------- #


def test_build_client_wraps_in_resilience_and_preserves_semantics() -> None:
    router = _router()
    dec = router.route(RequestAnalyzer.from_spec({"tool_calling": True, "streaming": True}))

    def factory(provider_id: str, model: str) -> OpenAICompatibleClient:
        return OpenAICompatibleClient(model=model, base_url="http://localhost:1", transport=FakeOpenAIServer())

    client = router.build_client(dec, factory, wrap_resilient=True)
    assert isinstance(client, ResilientLLMClient)
    # Routing delegated the execution to a plain conversation client; tool/usage
    # semantics preserved end-to-end.
    resp = client.chat([{"role": "user", "content": "hi"}], tools=[{"name": "e", "description": "x",
                      "input_schema": {"type": "object"}}])
    assert resp.tool_calls and resp.tool_calls[0].name == "echo"
    events = list(client.chat_stream([{"role": "user", "content": "x"}]))
    assert any(e.type == "done" for e in events)


def test_router_does_not_fabricate_unselected_execution() -> None:
    dec = RoutingDecision(request_id="x", policy="balanced", selected_provider=None, selected_model=None, candidate_count=0)
    with pytest.raises(NoSuitableModelError):
        _router().build_client(dec, lambda p, m: None)  # no selection -> error, no client