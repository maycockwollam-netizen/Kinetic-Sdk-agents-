"""Tests for the provider/model capability contract (llm/capabilities.py, Phase F).

Deterministic heuristic behaviour + registry overrides; never assumes a real
provider.
"""

from __future__ import annotations

import pytest

from kinetic_sdk.llm import (
    CapabilityRegistry,
    LLMModelCapabilities,
    LLMProviderMetadata,
    model_capabilities,
    provider_of_model,
)


def test_unknown_model_is_conservatively_all_false() -> None:
    caps = model_capabilities("some-future-model")
    assert caps.supports_streaming is False
    assert caps.supports_tool_calling is False
    assert caps.supports_vision is False
    assert caps.context_window is None


def test_anthropic_family_defaults() -> None:
    caps = model_capabilities("anthropic/claude-sonnet-4-5")
    assert caps.supports_streaming is True
    assert caps.supports_tool_calling is True
    assert caps.supports_vision is True
    # Reasoning is opaque on Claude — the heuristic stays conservative and
    # does not claim it (an app can assert it via CapabilityRegistry).
    assert caps.supports_reasoning is False
    assert caps.context_window == 200_000


def test_openai_family_defaults() -> None:
    caps = model_capabilities("openai/gpt-4o")
    assert caps.supports_vision is True
    assert caps.supports_reasoning is False
    caps5 = model_capabilities("openai/gpt-5")
    assert caps5.supports_reasoning is True


def test_o_series_are_reasoning_first() -> None:
    caps = model_capabilities("openai/o3")
    assert caps.supports_reasoning is True
    assert caps.supports_tool_calling is True


def test_gemini_is_multimodal() -> None:
    caps = model_capabilities("gemini/gemini-2.5-pro")
    assert caps.supports_vision is True
    assert caps.context_window == 1_000_000


def test_provider_of_model() -> None:
    assert provider_of_model("anthropic/claude-3") == "anthropic"
    assert provider_of_model("openai/gpt-4o") == "openai"
    assert provider_of_model("claude-sonnet-4") == "anthropic"
    assert provider_of_model("gemini-2.5-pro") == "google"
    assert provider_of_model("") is None


def test_registry_exact_override() -> None:
    reg = CapabilityRegistry()
    # Correct a wrong heuristic guess in one place (app owns the truth).
    reg.register("openai/gpt-4o", supports_vision=False, max_output_tokens=4096)
    caps = reg.resolve("openai/gpt-4o")
    assert caps.supports_vision is False
    assert caps.max_output_tokens == 4096
    # Untouched fields still inherit the family default (context_window).
    assert caps.context_window == 128_000


def test_registry_versioned_model_name_matches_exact_key() -> None:
    reg = CapabilityRegistry()
    reg.register("openai/gpt-4o", supports_vision=False)
    # A dated variant normalises to the same family key.
    assert reg.resolve("openai/gpt-4o-2024-05-13").supports_vision is False


def test_registry_regex_override() -> None:
    reg = CapabilityRegistry()
    reg.register(r"internal-.*", supports_streaming=True, regex=True)
    assert reg.resolve("internal-x7").supports_streaming is True
    assert reg.resolve("openai/gpt-4o").supports_streaming is True  # default


def test_registry_requires_some_override() -> None:
    reg = CapabilityRegistry()
    with pytest.raises(ValueError):
        reg.register("openai/gpt-4o")


def test_llm_model_capabilities_immutable_copy() -> None:
    base = LLMModelCapabilities(supports_streaming=True)
    changed = base.with_update(supports_tool_calling=True)
    assert base.supports_tool_calling is False  # original untouched
    assert changed.supports_streaming is True
    assert changed.supports_tool_calling is True


def test_provider_metadata_roundtrip() -> None:
    meta = LLMProviderMetadata(model="openai/gpt-4o", provider="openai", extra={"region": "us"})
    assert meta.to_dict() == {"model": "openai/gpt-4o", "provider": "openai", "extra": {"region": "us"}}