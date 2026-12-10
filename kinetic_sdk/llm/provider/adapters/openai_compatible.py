"""Native OpenAI-Chat-Completions-compatible adapter (no SDK, no litellm).

Covers OpenAI's Chat Completions wire format, plus any OpenAI-compatible
endpoint (self-hosted, proxies, ``/v1``-compatible servers) by pointing
``base_url`` at it. The conversation-level client speaks the SAME provider-
neutral contract as the rest of the SDK (``LLMResponse`` / ``ToolCall`` /
``StreamEvent``) and REUSES the transcription / parsing helpers from
``LiteLLMClient`` (which are already provider-neutral OpenAI-wire utilities) by
normalising JSON responses into attribute-objects — no duplicated parsing.

Transport is injectable, so conformance tests drive it with deterministic fake
servers. The default ``urllib`` transport performs the real HTTP call.
"""

from __future__ import annotations

import json
import types
import urllib.error
import urllib.request
from typing import Any, Callable, Iterator

from kinetic_sdk.llm.capabilities import model_capabilities
from kinetic_sdk.llm.client import LLMClient, LLMResponse, StreamEvent
from kinetic_sdk.llm.errors import LLMTimeoutError, to_llm_error
from kinetic_sdk.llm.provider.base import ProviderAdapter, ProviderBuildError
from kinetic_sdk.llm.provider.model import (
    ProviderCapabilities,
    ProviderConfig,
    ProviderMetadata,
    SecretResolver,
)
from kinetic_sdk.secret.value import SecretValue

#: transport(method, url, headers, body, timeout) -> (status, headers, body_bytes)
Transport = Callable[[str, str, dict[str, str], bytes, float | None], tuple[int, dict[str, str], bytes]]


def _default_transport(method: str, url: str, headers: dict[str, str],
                       body: bytes, timeout: float | None) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # type: ignore[arg-type]
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        return exc.code, dict(exc.headers.items()), payload
    except urllib.error.URLError as exc:
        raise LLMTimeoutError(f"connection to {url} failed: {exc}") from exc


class _StatusError(Exception):
    """A provider HTTP error carrying a status code (fed to to_llm_error)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status


def _to_ns(value: Any) -> Any:
    """Recursively normalise JSON to nested SimpleNamespace (for reuse)."""
    if isinstance(value, dict):
        return types.SimpleNamespace(
            **{k: _to_ns(v) for k, v in value.items()}
        )
    if isinstance(value, list):
        return [_to_ns(v) for v in value]
    return value


class OpenAICompatibleClient(LLMClient):
    """Speaks the OpenAI Chat Completions wire over an injectable transport."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: SecretValue | None = None,
        api_key_header: str = "Authorization",
        api_key_scheme: str = "Bearer",
        api_version: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
        max_tokens: int = 4096,
        default_params: dict[str, Any] | None = None,
        transport: Transport = _default_transport,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._api_version = api_version
        self._api_key = api_key
        self._api_key_header = api_key_header
        self._api_key_scheme = api_key_scheme
        self._extra_headers = dict(extra_headers or {})
        self._timeout = timeout
        self.max_tokens = max_tokens
        self._default_params = dict(default_params or {})
        self._transport = transport

    # --- internals ------------------------------------------------------

    def _post(self, body: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        payload = json.dumps(body).encode("utf-8")
        path = "chat/completions"
        base = self._base_url.rstrip("/")
        prefix = f"/{self._api_version}" if self._api_version else ""
        if base.endswith("/v1"):
            url = f"{base}{prefix}/{path}"
        else:
            url = f"{base}{prefix}/v1/{path}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._extra_headers,
        }
        if self._api_key is not None:
            value = self._api_key.reveal()
            if self._api_key_scheme:
                auth = f"{self._api_key_scheme} {value}"
            else:
                auth = value
            headers[self._api_key_header] = auth
        return self._transport("POST", url, headers, payload, self._timeout)

    def _build_body(self, messages, tools, system, **kwargs) -> dict[str, Any]:
        from kinetic_sdk.llm.client import LiteLLMClient

        body: dict[str, Any] = {
            "model": self.model,
            "messages": LiteLLMClient._translate_messages(messages, system),
            "max_tokens": kwargs.pop("max_tokens", self.max_tokens),
            **self._default_params,
        }
        translated = LiteLLMClient._translate_tools(tools)
        if translated is not None:
            body["tools"] = translated
        body.update(kwargs)
        return body

    # --- public API -----------------------------------------------------

    def chat(  # type: ignore[override]
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        from kinetic_sdk.llm.client import LiteLLMClient

        body = self._build_body(messages, tools, system, **kwargs)
        body["stream"] = False
        status, headers, raw = self._post(body)
        if status >= 400:
            text = raw.decode("utf-8", "replace")
            raise to_llm_error(_StatusError(status, text), provider="openai_compatible")
        data = json.loads(raw.decode("utf-8"))
        response = LiteLLMClient._parse_response(_to_ns(data))
        return response

    def chat_stream(  # type: ignore[override]
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> Iterator[StreamEvent]:
        from kinetic_sdk.llm.client import LiteLLMClient

        body = self._build_body(messages, tools, system, **kwargs)
        body["stream"] = True
        status, headers, raw = self._post(body)
        if status >= 400:
            text = raw.decode("utf-8", "replace")
            raise to_llm_error(_StatusError(status, text), provider="openai_compatible")

        text_buf: list[str] = []
        tool_fragments: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None
        usage: dict[str, int] = {}
        for line in raw.decode("utf-8").splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                chunk = _to_ns(json.loads(payload))
            except json.JSONDecodeError:
                continue
            # A usage-only chunk carries no choices — read it before the
            # (possibly absent) choices block.
            u = getattr(chunk, "usage", None)
            if u is not None:
                usage.update(LiteLLMClient._parse_usage(chunk))
            try:
                choice = chunk.choices[0]
            except (AttributeError, IndexError):
                continue
            delta = getattr(choice, "delta", None)
            if delta is not None:
                delta_text = getattr(delta, "content", None)
                if delta_text:
                    text_buf.append(str(delta_text))
                    yield StreamEvent(type="text", delta=str(delta_text))
                raw_calls = getattr(delta, "tool_calls", None) or []
                for rc in raw_calls:
                    fn = getattr(rc, "function", None)
                    if fn is None:
                        continue
                    index = getattr(rc, "index", None)
                    slot = tool_fragments.setdefault(
                        index if isinstance(index, int) else 0,
                        {"id": "", "name": "", "args": []},
                    )
                    rid = getattr(rc, "id", None)
                    if rid:
                        slot["id"] = rid
                    fname = getattr(fn, "name", None)
                    if fname:
                        slot["name"] = fname
                    frag = getattr(fn, "arguments", None)
                    if frag:
                        slot["args"].append(frag)
            fr = getattr(choice, "finish_reason", None)
            if fr:
                stop_reason = LiteLLMClient._map_stop_reason(fr)
            u = getattr(chunk, "usage", None)
            if u is not None:
                usage.update(LiteLLMClient._parse_usage(chunk))

        tool_calls = [
            LiteLLMClient._tool_call_from_fragments(slot)
            for _, slot in sorted(tool_fragments.items())
        ]
        final = LLMResponse(
            content="".join(text_buf),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            raw=None,
        )
        yield StreamEvent(type="done", delta=final)


DEFAULT_OPENAI_COMPATIBLE_CAPS = ProviderCapabilities(
    supports_streaming=True,
    supports_tool_calling=True,
    supports_structured_output=False,
    supports_vision=False,
    supports_reasoning=False,
)


class OpenAICompatibleAdapter(ProviderAdapter):
    """Adapter for OpenAI and any OpenAI-Chat-Completions-compatible endpoint.

    ``provider_id="openai_compatible"``. Configure ``base_url`` to the provider
    (e.g. ``https://api.openai.com`` or a self-hosted ``http://localhost:port``).
    """

    provider_id = "openai_compatible"
    version = "1"
    display_name = "OpenAI Chat Completions (native)"
    default_capabilities = DEFAULT_OPENAI_COMPATIBLE_CAPS

    def validate_config(self, config: ProviderConfig) -> list[str]:
        errors = super().validate_config(config)
        if config.endpoint is None:
            errors.append("openai_compatible requires an endpoint.base_url")
        if config.model is None:
            errors.append("openai_compatible requires a model")
        return errors

    def build_client(
        self, config: ProviderConfig, *, resolver: SecretResolver | None = None
    ) -> LLMClient:
        if config.endpoint is None:
            raise ProviderBuildError("openai_compatible requires an endpoint")
        credentials = config.credentials
        api_key = credentials.resolved_value(resolver) if credentials else None
        header = None
        scheme = "Bearer"
        if credentials is not None:
            header = credentials.api_key_header
            scheme = credentials.api_key_scheme
        return OpenAICompatibleClient(
            model=config.model or "",
            base_url=config.endpoint.base_url,
            api_version=config.endpoint.api_version,
            api_key=api_key,
            api_key_header=header or "Authorization",
            api_key_scheme=scheme,
            extra_headers=dict(config.endpoint.extra_headers),
            timeout=config.timeout,
            max_tokens=int(config.params.get("max_tokens", 4096)),
            default_params=dict(config.params),
        )

    def capabilities_for(self, config: ProviderConfig, *, catalog: Any = None) -> ProviderCapabilities:
        if config.capabilities is not None:
            return config.capabilities
        if catalog is not None and config.model:
            caps = catalog.capabilities_for(self.provider_id, config.model)
            if caps is not None:
                return caps

        return model_capabilities(config.model or "")

    def metadata_for(self, config: ProviderConfig, *, catalog: Any = None) -> ProviderMetadata:
        if config.metadata is not None:
            return config.metadata
        return ProviderMetadata(model=config.model or "", provider=self.provider_id)