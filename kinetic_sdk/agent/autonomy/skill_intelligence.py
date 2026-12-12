"""#200 — Agent Skill Intelligence engine (discovery, selection, lifecycle, audit)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

__all__ = ["SkillInfo", "SkillIntelligence", "SkillRegistryResult"]


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str = ""
    capabilities: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    version: str = "1"
    enabled: bool = True
    provenance: str = ""
    requires_permission: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "capabilities": list(self.capabilities), "requirements": list(self.requirements),
                "version": self.version, "enabled": self.enabled, "provenance": self.provenance}


@dataclass(frozen=True)
class SkillRegistryResult:
    selected: str
    reasons: tuple[str, ...]
    rejected: tuple[tuple[str, str], ...]
    audit: tuple[str, ...] = ()


class SkillIntelligence:
    """Registers/lists skills and selects by capability match with provenance.

    The audit trail is a bounded ring (``max_audit``); when full the oldest
    entries are evicted. The skill map itself is bounded by explicit
    registration.
    """

    DEFAULT_MAX_AUDIT = 500

    def __init__(self, max_audit: int = DEFAULT_MAX_AUDIT) -> None:
        if max_audit <= 0:
            raise ValueError("max_audit must be positive")
        self._skills: dict[str, SkillInfo] = {}
        self._audit: deque[str] = deque(maxlen=max_audit)
        self._dropped = 0

    def register(self, skill: SkillInfo) -> None:
        self._skills[skill.name] = skill
        self._append_audit(f"registered {skill.name}")

    def _append_audit(self, entry: str) -> None:
        if len(self._audit) >= self._audit.maxlen:  # type: ignore[operator]
            self._dropped += 1
        self._audit.append(entry)

    @property
    def dropped(self) -> int:
        """Count of audit entries evicted because the ring was full."""
        return self._dropped

    def validate(self, name: str) -> bool:
        s = self._skills.get(name)
        return bool(s and s.enabled)  # a new/disabled skill is never auto-trusted

    def enable(self, name: str) -> bool:
        if name not in self._skills:
            return False
        a = self._skills[name]
        self._skills[name] = SkillInfo(name=a.name, description=a.description,
                                       capabilities=a.capabilities, requirements=a.requirements,
                                       version=a.version, enabled=True, provenance=a.provenance,
                                       requires_permission=a.requires_permission)
        self._append_audit(f"enabled {name}")
        return True

    def select(self, required_capabilities: list[str], required_permissions: set[str] | None = None) -> SkillRegistryResult:
        if not self._skills:
            return SkillRegistryResult(selected="", reasons=("no skills registered",), rejected=())
        perms = required_permissions or set()
        candidates = []
        rejected = []
        for name, s in self._skills.items():
            if not s.enabled:
                rejected.append((name, "disabled"))
                continue
            if s.requires_permission and perms:
                rejected.append((name, "missing permission"))
                continue
            matched = sum(1 for c in required_capabilities if c in s.capabilities)
            if matched == 0:
                rejected.append((name, "no matching capability"))
                continue
            candidates.append((matched, name))
        candidates.sort(key=lambda t: (-t[0], t[1]))
        if not candidates:
            return SkillRegistryResult(selected="", reasons=("no compatible skill",),
                                       rejected=tuple(rejected), audit=tuple(self._audit))
        return SkillRegistryResult(selected=candidates[0][1], reasons=(f"matches {required_capabilities}",),
                                   rejected=tuple(rejected), audit=tuple(self._audit))

    def audit_log(self) -> tuple[str, ...]:
        return tuple(self._audit)