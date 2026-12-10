"""Provider / model capability contract (LLM Engine, Phase F).

A model endpoint is not one capability blob: streaming, tool calling, vision,
reasoning, structured output, context window and max output tokens all vary
by provider and by model. Routers and the agent loop must not assume every
model does everything.

This module provides:

* :class:`LLMModelCapabilities` — an immutable flag set + size limits.
* :class:`LLMProviderMetadata` — identity metadata preserved across calls
  (provider + model + arbitrary provider-specific extras).
* :class:`CapabilityRegistry` — keyword/name overrides layered over a
  conservative default heuristic, so an application corrects a wrong guess in
  ONE place instead of hardcoding the universe of models into routing logic.
* :func:`model_capabilities` — resolves a model string to capabilities.

The heuristic intentionally stays CONSERVATIVE and family-based — it does NOT
encode a full per-model table (that is application data, not engine logic).
Anything non-obvious should come from :class:`CapabilityRegistry` overrides.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping

#: Modalities a model can accept on input (subset flags; "" covers text).
_Modality = str


@dataclass(frozen=True)
class LLMModelCapabilities:
    """Immutable statement of what a model endpoint can do.

    All flags default to conservative ``None``/empty (unknown), so a
    capability is only claimed once it can be verified.
    """

    supports_streaming: bool = False
    supports_tool_calling: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False
    supports_structured_output: bool = False
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: frozenset[str] = field(default_factory=frozenset)

    def with_update(self, **changes: Any) -> "LLMModelCapabilities":
        """Return a copy with *changes* applied (immutability helper)."""
        return replace(self, **changes)


@dataclass(frozen=True)
class LLMProviderMetadata:
    """Provider identity preserved across a call.

    Detached from the transport so it can ride along with an
    :class:`~kinetic_sdk.llm.models.LLMResponse` or an event without leaking a
    provider-specific type into the Agent Engine.
    """

    model: str
    provider: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "provider": self.provider, "extra": dict(self.extra)}


def provider_of_model(model: str) -> str | None:
    """Best-effort provider name for a LiteLLM-style ``model`` string.

    Handles ``"p/provider/name"`` (LiteLLM prefix form) and a bare family
    guess. Returns ``None`` when it cannot decide — never raises.
    """
    if not model:
        return None
    parts = model.split("/", 1)
    if len(parts) == 2 and parts[0]:
        return parts[0]
    lowered = model.lower()
    if any(k in lowered for k in ("claude", "anthropic")):
        return "anthropic"
    if "gemini" in lowered:
        return "google"
    if any(k in lowered for k in ("gpt", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    if any(k in lowered for k in ("llama", "mistral", "mixtral", "codegemma")):
        return "meta" if "llama" in lowered else None
    if "glm" in lowered or "zhipu" in lowered:
        return "zhipu"
    return None


def _default_capabilities(model: str) -> LLMModelCapabilities:
    """Conservative family-based defaults for a model string.

    Never exhaustive; exact values belong in :class:`CapabilityRegistry`.
    Unhandled models get the empty (all-``False``) default.
    """
    lowered = model.lower()
    caps = LLMModelCapabilities(
        supports_tool_calling=True,
        supports_streaming=True,
    )
    # Anthropic Claude
    if "claude" in lowered or "anthropic" in lowered:
        # API supports vision broadly on 3/3.5/4; reasoning is opaque.
        return caps.with_update(
            supports_vision=True,
            context_window=200_000,
            max_output_tokens=64_000,
        )
    # OpenAI
    if any(k in lowered for k in ("gpt-4o", "gpt-5", "gpt-4.1", "gpt-4")):
        return caps.with_update(
            supports_vision="vision" in lowered or "gpt-4o" in lowered or "gpt-4.1" in lowered,
            supports_reasoning="gpt-5" in lowered,
            context_window=128_000,
            max_output_tokens=32_768 if "gpt-5" in lowered else 16_384,
        )
    if any(k in lowered for k in ("o1", "o3", "o4")):
        # o-series are reasoning-first and support tool calls + streaming.
        return caps.with_update(
            supports_reasoning=True,
            supports_vision="o4" in lowered,
            context_window=200_000,
            max_output_tokens=100_000,
        )
    # Google Gemini
    if "gemini" in lowered:
        return caps.with_update(
            supports_vision=True,
            context_window=1_000_000,
            max_output_tokens=8_192,
        )
    # Llama / Mistral (chat-tuned instruction builds)
    if any(k in lowered for k in ("llama", "mistral", "mixtral")):
        return caps.with_update(
            supports_vision="vision" in lowered,
            context_window=128_000 if "llama" in lowered else 32_768,
            max_output_tokens=4_096,
        )
    # Zhipu GLM
    if "glm" in lowered:
        return caps.with_update(context_window=128_000, max_output_tokens=4_096)
    return LLMModelCapabilities()


_TRAILING_VERSION = re.compile(r"[-: /]?(latest|-?\d+([.-]\d+)*)", re.IGNORECASE)


def _normalise_model_key(model: str) -> str:
    """Lowercased model string with a trailing version stripped for matching.

    ``"openai/gpt-4o"`` -> ``"openai/gpt-4o"``; ``"gpt-4o-2024-05-13"`` ->
    ``"gpt-4o"`` so a versioned name matches its family override.
    """
    key = model.strip().lower()
    key = _TRAILING_VERSION.sub("", key).rstrip("/")
    return key


class CapabilityRegistry:
    """Name/regex -> :class:`LLMModelCapabilities` overrides.

    ``register`` stores an exact key or a regex pattern. ``resolve`` returns
    the merged capabilities for a model string (default heuristic + the most
    specific matching override). This is where an application corrects a
    wrong heuristic guess for its fleet — the engine ships the heuristic, the
    app owns the truth.
    """

    def __init__(self) -> None:
        self._exact: dict[str, LLMModelCapabilities] = {}
        self._regex: list[tuple[re.Pattern, LLMModelCapabilities]] = []

    def register(
        self,
        key: str,
        caps: LLMModelCapabilities | None = None,
        *,
        regex: bool = False,
        **changes: Any,
    ) -> None:
        """Register a capability override for a model key or regex pattern.

        Exactly one of *caps* or keyword *changes* must be given (keywords are
        folded onto the default set). When *regex* is True, *key* is compiled
        as a regex and matched against the normalised model string.
        """
        if caps is None and not changes:
            raise ValueError("provide capabilities via `caps=` or keyword overrides")
        value = caps if caps is not None else LLMModelCapabilities().with_update(**changes)
        if regex:
            self._regex.append((re.compile(key, re.IGNORECASE), value))
        else:
            self._exact[_normalise_model_key(key)] = value

    @staticmethod
    def _overrides(override: LLMModelCapabilities) -> dict[str, Any]:
        """Explicitly-set fields of *override* (skip defaults the registry is
        not overriding, and skip a merely-empty input-modalities set)."""
        changes: dict[str, Any] = {}
        for f in fields(LLMModelCapabilities):
            value = getattr(override, f.name)
            if f.name == "input_modalities":
                if value:
                    changes[f.name] = value
            elif value is not None:
                changes[f.name] = value
        return changes

    def resolve(self, model: str) -> LLMModelCapabilities:
        """Return heuristic defaults merged with the best matching override.

        Exact-name matches override the regex list and the default heuristic;
        every matching regex is applied in registration order on top (later
        wins). Only non-``None``/non-empty override fields take effect, so a
        partial override never erases a family default it does not touch.
        """
        key = _normalise_model_key(model)
        caps = _default_capabilities(model)
        exact = self._exact.get(key)
        if exact is not None:
            caps = caps.with_update(**self._overrides(exact))
        for pattern, value in self._regex:
            if pattern.search(key):
                caps = caps.with_update(**self._overrides(value))
        return caps


def model_capabilities(model: str) -> LLMModelCapabilities:
    """Convenience one-off: heuristic capabilities for *model* (no overrides)."""
    return _default_capabilities(model)


__all__ = [
    "CapabilityRegistry",
    "LLMModelCapabilities",
    "LLMProviderMetadata",
    "model_capabilities",
    "provider_of_model",
]