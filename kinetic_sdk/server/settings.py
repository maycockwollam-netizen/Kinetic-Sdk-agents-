"""Mutable server settings shared between the HTTP layer and an agent factory.

The ``kinetic serve`` CLI keeps its LLM config here (model / base_url /
api_key): the UI edits it over ``GET``/``POST /settings`` and the
``agent_factory`` reads :meth:`ServerSettings.snapshot` when it builds an
agent.
"""

from __future__ import annotations

import threading
from typing import Any, Iterable


class ServerSettings:
    """Mutable runtime settings shared between the HTTP layer and a factory.

    * ``secret_keys`` are NEVER returned by :meth:`public` — only whether each
      is set (``secrets_set``), so an API key never travels back to the browser.
    * :meth:`update` ignores ``None`` values, letting a client submit a blank
      secret field without wiping an already-configured one.
    """

    def __init__(
        self,
        initial: dict[str, Any] | None = None,
        *,
        secret_keys: Iterable[str] = (),
    ) -> None:
        self._data: dict[str, Any] = dict(initial or {})
        self._secret_keys = set(secret_keys)
        self._lock = threading.RLock()

    def snapshot(self) -> dict[str, Any]:
        """Plain copy of ALL settings, including secrets (server-side use only)."""
        with self._lock:
            return dict(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def public(self) -> dict[str, Any]:
        """Client-safe view: secrets replaced by ``secrets_set`` booleans."""
        with self._lock:
            return self._public_from(self._data)

    def update(self, changes: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, value in changes.items():
                if value is None:
                    continue
                self._data[str(key)] = value
            return self._public_from(self._data)

    def _public_from(self, data: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in data.items() if k not in self._secret_keys}
        out["secrets_set"] = {k: bool(data.get(k)) for k in self._secret_keys}
        return out