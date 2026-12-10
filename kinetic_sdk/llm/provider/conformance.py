"""Shared provider conformance harness (LLM Provider Infrastructure, PR #184).

A single battery of deterministic checks that ANY conversation client must pass
for the capabilities it declares. It drives the client over a fake
OpenAI-wire server (no network, no API keys), so the SAME suite validates a
native adapter and (via composition) a LiteLLM-backed client.

:class:`ProviderConformanceSuite` runs checks and returns a :class:`ConformanceReport`
of ``{check: passed|failed|skipped}``. A failing check raises inside :meth:`run`
so tests get an immediate trace; :meth:`report` can also run non-fatally.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from kinetic_sdk.llm.capabilities import LLMModelCapabilities as ProviderCapabilities
from kinetic_sdk.llm.errors import LLMError, is_retryable_error


class FakeOpenAIServer:
    """Deterministic fake OpenAI-wire server (transport-callable).

    Records every request so the suite can verify request normalization; the
    response is chosen from an optional script (FIFO) or a default by mode.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.script: list[tuple[int, dict[str, Any]]] = []  # (status, body)

    def __call__(self, method: str, url: str, headers: dict[str, str],
                 body: bytes, timeout: float | None = None) -> tuple[int, dict[str, str], bytes]:
        req = json.loads(body.decode("utf-8"))
        self.requests.append(req)
        if self.script:
            status, payload = self.script.pop(0)
            data = json.dumps(payload).encode("utf-8")
            if "text/event-stream" in str(headers.get("Accept", "")):
                pass
            return (status, {"Content-Type": "application/json"}, data)
        return (200, {"Content-Type": "application/json"}, self._ok_for(req))

    # --- default responders --------------------------------------------

    @staticmethod
    def _ok_for(req: dict[str, Any]) -> bytes:
        if req.get("stream"):
            return FakeOpenAIServer._df_stream_text().encode("utf-8")
        if req.get("tools"):
            return FakeOpenAIServer._df_tool_call().encode("utf-8")
        return FakeOpenAIServer._df_text().encode("utf-8")

    @staticmethod
    def _df_text() -> str:
        return json.dumps({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello world"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
        })

    @staticmethod
    def _df_tool_call() -> str:
        return json.dumps({
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call_1", "type": "function",
                                "function": {"name": "echo", "arguments": "{\"message\": \"hi\"}"}}]},
                "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 3},
        })

    @staticmethod
    def _df_stream_text() -> str:
        return (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Hell"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"o"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            'data: {"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
            "data: [DONE]\n\n"
        )

    def respond_error(self, status: int, message: str = "boom") -> None:
        self.script.append((status, {"error": {"message": message, "type": "error"}}))


@dataclass
class ConformanceReport:
    results: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> int:
        return sum(1 for v in self.results.values() if v == "passed")

    @property
    def failed(self) -> int:
        return sum(1 for v in self.results.values() if v == "failed")

    @property
    def ok(self) -> bool:
        return self.failed == 0


class ProviderConformanceSuite:
    """Run the shared check battery against a conversation client factory."""

    def __init__(
        self,
        client_factory: Callable[[FakeOpenAIServer], Any],
        *,
        capabilities: ProviderCapabilities | None = None,
    ) -> None:
        self._factory = client_factory
        self._capabilities = capabilities or ProviderCapabilities()

    # --- checks ---------------------------------------------------------

    def check_text_request(self, server: FakeOpenAIServer, client: Any) -> None:
        response = client.chat(
            [{"role": "user", "content": "hi"}], system="be concise"
        )
        assert response.content == "hello world"
        req = server.requests[-1]
        assert req["messages"][0] == {"role": "system", "content": "be concise"}
        assert req["messages"][1] == {"role": "user", "content": "hi"}
        assert req["stream"] is False

    def check_tool_call_normalization(self, server: FakeOpenAIServer, client: Any) -> None:
        response = client.chat(
            [{"role": "user", "content": "call"}],
            tools=[{"name": "echo", "description": "echo", "input_schema": {"type": "object",
                    "properties": {"message": {"type": "string"}}, "required": ["message"]}}],
        )
        assert len(response.tool_calls) == 1
        call = response.tool_calls[0]
        assert call.name == "echo"
        assert call.arguments == {"message": "hi"}
        assert response.stop_reason == "tool_use"
        req = server.requests[-1]
        assert req["tools"][0]["type"] == "function"
        assert req["tools"][0]["function"]["name"] == "echo"

    def check_usage_normalization(self, server: FakeOpenAIServer, client: Any) -> None:
        response = client.chat([{"role": "user", "content": "x"}])
        assert response.usage.get("input_tokens") == 7
        assert response.usage.get("output_tokens") == 2

    def check_error_mapping(self, server: FakeOpenAIServer, client: Any) -> None:
        server.respond_error(429)
        try:
            client.chat([{"role": "user", "content": "x"}])
            raise AssertionError("expected a rate-limit error")
        except LLMError as exc:
            assert is_retryable_error(exc) is True
        server.respond_error(401)
        try:
            client.chat([{"role": "user", "content": "x"}])
            raise AssertionError("expected an auth error")
        except LLMError as exc:
            assert is_retryable_error(exc) is False

    def check_streaming(self, server: FakeOpenAIServer, client: Any) -> None:
        events = list(client.chat_stream([{"role": "user", "content": "x"}]))
        texts = [e.delta for e in events if e.type == "text"]
        assert "".join(texts) == "Hello"
        done = [e for e in events if e.type == "done"][-1]
        assert done.delta.content == "Hello"
        assert done.delta.usage.get("input_tokens") == 4

    def check_capability_declared(self) -> None:
        # A suite only runs a streaming/direct-LLM check if declared; at minimum
        # the object must exist and be coherent.
        assert isinstance(self._capabilities, ProviderCapabilities)

    # --- runner ---------------------------------------------------------

    def run(self, *, fatal: bool = True) -> ConformanceReport:
        server = FakeOpenAIServer()
        client = self._factory(server)
        report = ConformanceReport()

        def should(name: str) -> bool:
            mapping = {
                "text_request": True,
                "usage_normalization": True,
                "error_mapping": True,
                "tool_call_normalization": self._capabilities.supports_tool_calling,
                "streaming": self._capabilities.supports_streaming,
            }
            return mapping.get(name, True)

        checks: dict[str, Callable[[], None]] = {
            "capability_declared": lambda: self.check_capability_declared(),
            "text_request": lambda: self.check_text_request(server, client),
            "usage_normalization": lambda: self.check_usage_normalization(server, client),
            "error_mapping": lambda: self.check_error_mapping(server, client),
        }
        if should("tool_call_normalization"):
            checks["tool_call_normalization"] = lambda: self.check_tool_call_normalization(server, client)
        if should("streaming"):
            checks["streaming"] = lambda: self.check_streaming(server, client)

        for name, fn in checks.items():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - report with detail
                report.results[name] = f"failed: {type(exc).__name__}: {exc}"
                if fatal:
                    raise
                continue
            report.results[name] = "passed"
        return report