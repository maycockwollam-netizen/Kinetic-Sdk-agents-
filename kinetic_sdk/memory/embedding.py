"""Embedding providers for vector memory (Memory Engine).

Provider-neutral interface plus the lazy LiteLLM wrapper. Kept separate from
the cosine vector store (:mod:`kinetic_sdk.memory.vector`) so an embedding
backend can be swapped without touching the index, and the optional ``litellm``
import stays out of the store module (core remains zero-dependency).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from kinetic_sdk.secret import SecretValue


class EmbeddingClient(ABC):
    """Provider-neutral embedding API; implementations return one vector/text."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LiteLLMEmbeddingClient(EmbeddingClient):
    """Lazy LiteLLM embedding wrapper (requires ``kinetic-agent-sdk[llm]``)."""

    def __init__(self, model: str, api_key: str | SecretValue | None = None) -> None:
        self.model, self._api_key = (
            model,
            SecretValue(api_key) if isinstance(api_key, str) else api_key,
        )
        try:
            import litellm  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("LiteLLMEmbeddingClient requires kinetic-agent-sdk[llm]") from exc
        self._litellm = litellm

    def embed(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self.model, "input": texts}
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key.reveal()
        return [item["embedding"] for item in self._litellm.embedding(**kwargs).data]