"""Multiple named provider profiles with persistence.

Profiles hold *configuration* only — never the API key. Each profile records
which provider + model it targets and a ``secret_ref`` naming where its key
lives in a :class:`~kinetic_sdk.secret.registry.SecretRegistry` (defaults to
``provider.<profile>.api_key``). Runtime clients are produced by mapping a
profile onto :class:`~kinetic_sdk.llm.registry.LLMProfile`, so the existing
``LLMRegistry`` / ``FallbackLLMClient`` machinery is reused unchanged.

One profile's settings never bleed into another: every field is per-profile,
and favourites / default are stored per profile.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ProviderProfile:
    """A named, persistable provider configuration (no secrets)."""

    name: str
    provider: str
    model: str
    api_base: str | None = None
    #: Key into a SecretRegistry; the default is ``provider.<name>.api_key``.
    secret_ref: str | None = None
    favorite: bool = False
    is_default: bool = False
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.model:
            raise ValueError("profile name and model must be non-empty")
        if not self.created_at:
            self.created_at = _utcnow()
        if not self.updated_at:
            self.updated_at = self.created_at
        if not self.secret_ref:
            self.secret_ref = f"provider.{self.name}.api_key"

    def touch(self) -> None:
        self.updated_at = _utcnow()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProfileStore:
    """Atomic JSON persistence for a list of :class:`ProviderProfile`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def save(self, profiles: list[ProviderProfile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [p.to_dict() for p in profiles]
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(self.path)

    def load(self) -> list[ProviderProfile]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):  # tolerate a name->profile mapping too
            raw = list(raw.values())
        if not isinstance(raw, list):
            raise ValueError("profile store must contain a JSON array")
        return [ProviderProfile(**{k: v for k, v in item.items() if k in ProviderProfile.__dataclass_fields__}) for item in raw]


class ProfileManager:
    """In-memory registry over a :class:`ProfileStore` (defers I/O to store)."""

    def __init__(self, store: ProfileStore) -> None:
        self._store = store
        self._profiles: list[ProviderProfile] = store.load()

    def all(self) -> list[ProviderProfile]:
        return list(self._profiles)

    def get(self, name: str) -> ProviderProfile:
        for profile in self._profiles:
            if profile.name == name:
                return profile
        raise KeyError(f"unknown provider profile {name!r}")

    def add(self, profile: ProviderProfile, *, replace: bool = False) -> None:
        if self.exists(profile.name) and not replace:
            raise ValueError(f"profile {profile.name!r} already exists")
        self._profiles = [p for p in self._profiles if p.name != profile.name]
        if profile.is_default or not any(p.is_default for p in self._profiles):
            profile.is_default = True
        self._profiles.append(profile)
        self._persist()

    def remove(self, name: str) -> bool:
        before = len(self._profiles)
        self._profiles = [p for p in self._profiles if p.name != name]
        if len(self._profiles) == before:
            return False
        # keep exactly one default
        if not any(p.is_default for p in self._profiles) and self._profiles:
            self._profiles[0].is_default = True
        self._persist()
        return True

    def exists(self, name: str) -> bool:
        return any(p.name == name for p in self._profiles)

    def default(self) -> ProviderProfile | None:
        for profile in self._profiles:
            if profile.is_default:
                return profile
        return self._profiles[0] if self._profiles else None

    def set_default(self, name: str) -> None:
        for profile in self._profiles:
            profile.is_default = profile.name == name
        self._persist()

    def set_favorite(self, name: str, favorite: bool) -> None:
        self.get(name).favorite = bool(favorite)
        self._persist()

    def favorites(self) -> list[ProviderProfile]:
        return [p for p in self._profiles if p.favorite]

    def _persist(self) -> None:
        self._store.save(self._profiles)