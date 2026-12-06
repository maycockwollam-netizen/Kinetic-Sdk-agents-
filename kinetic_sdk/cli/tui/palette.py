"""Command palette (Ctrl+P / `/palette`).

Implemented as a Textual **command provider**, so Ctrl+P opens the built-in
palette populated with *our* searchable entries (commands, models, sessions,
tools, provider profiles). Selecting an entry runs a UI-thread action — the
palette never executes tools itself, it only dispatches to the existing
runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

from textual.command import DiscoveryHit, Hit, Provider

Action = Callable[[], None]


@dataclass
class PaletteEntry:
    label: str
    category: str
    action: Action | None = None
    info: str = ""


def build_palette_entries(app: Any) -> list[PaletteEntry]:
    """Collect searchable entries from the current app state."""
    entries: list[PaletteEntry] = []

    from kinetic_sdk.cli.tui import slash

    for name in sorted(slash.SLASH_COMMANDS):
        cmd = name

        def _run_cmd(cmd: str = cmd) -> None:
            from kinetic_sdk.cli.tui import slash as _slash

            _slash.run_slash(app.chat_screen, cmd)

        entries.append(PaletteEntry(cmd, "command", _run_cmd, "slash command"))

    # models / provider profiles
    try:
        manager = app.provider_manager()
        for profile in manager.profiles.all():
            name = profile.name

            def _activate(name: str = name) -> None:
                app.activate_profile(name)

            entries.append(PaletteEntry(f"{profile.model} ({profile.provider})", "model", _activate, f"profile {name}"))
    except Exception:  # noqa: BLE001 - palette must never crash on discovery
        pass

    # sessions
    try:

        for session in app.chat_screen.list_sessions()[:20]:
            sid = session.id

            def _resume(sid: str = sid) -> None:
                app.chat_screen.switch_session(sid)

            entries.append(PaletteEntry(sid, "session", _resume, f"{session.message_count} msgs"))
    except Exception:  # noqa: BLE001
        pass

    # tools
    try:
        for schema in app.agent.tool_schemas():
            name = schema.get("name", "?")

            def _tool(name: str = name) -> None:
                app.chat_screen.show_system(f"tool: {name}")

            entries.append(PaletteEntry(name, "tool", _tool, str(schema.get("description", ""))[:60]))
    except Exception:  # noqa: BLE001
        pass

    return entries


class KineticCommands(Provider):
    """Expose kinetic commands/models/sessions/tools in the Ctrl+P palette."""

    def _entries(self) -> list[PaletteEntry]:
        return build_palette_entries(self.app)

    async def search(self, query: str) -> AsyncIterator[Hit]:
        q = (query or "").strip().lower()
        for entry in self._entries():
            if not q or q in entry.label.lower() or q in entry.category.lower() or q in entry.info.lower():
                yield Hit(
                    score=1.0,
                    match_display=f"[{entry.category}] {entry.label}",
                    command=entry.action or (lambda: None),
                    text=entry.label,
                    help=entry.info or entry.category,
                )

    async def discover(self) -> AsyncIterator[DiscoveryHit]:
        for entry in self._entries()[:50]:
            yield DiscoveryHit(
                display=f"[{entry.category}] {entry.label}",
                command=entry.action or (lambda: None),
                text=entry.label,
                help=entry.info or entry.category,
            )