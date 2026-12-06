"""Slash-command handlers for the TUI chat.

Every command below has a real SDK/module backend — none are decorative.
Handlers run on the UI thread and render their output into the conversation
flow (``screen.show_system`` / ``screen.show_markdown`` / ``screen.show_error``).
The command with no backend (e.g. agent selection in a single-agent runtime)
reports the facts instead of pretending.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a runtime cycle
    from kinetic_sdk.cli.tui.screens import ChatScreen

Handler = Callable[["ChatScreen", str], None]


def _project_dir(screen: "ChatScreen") -> Path:
    return Path.cwd() / ".kinetic"


def _cmd_help(screen: "ChatScreen", _arg: str) -> None:
    lines = ["**Slash commands**", ""]
    for name in sorted(SLASH_COMMANDS):
        lines.append(f"- `{name}` — {SLASH_COMMANDS[name].__doc__ or ''}")
    screen.show_markdown("\n".join(lines))


def _cmd_exit(screen: "ChatScreen", _arg: str) -> None:
    screen.app.exit()


def _cmd_reset(screen: "ChatScreen", _arg: str) -> None:
    screen.reset_conversation()


def _cmd_clear(screen: "ChatScreen", _arg: str) -> None:
    screen.chat_view.clear()


def _cmd_diff(screen: "ChatScreen", _arg: str) -> None:
    """Show the working-tree diff (git)."""
    try:
        proc = subprocess.run(
            ["git", "--no-pager", "diff", "--stat"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        diff = (proc.stdout or proc.stderr or "no changes").strip()[:3000]
    except (OSError, subprocess.SubprocessError):
        diff = "git not available in this workspace"
    screen.show_markdown(f"```\n{diff}\n```")


def _cmd_plan(screen: "ChatScreen", _arg: str) -> None:
    """Show whether plan mode is active."""
    status = "ON" if screen.kinetic_app.plan_mode else "OFF"
    screen.show_system(f"plan mode: {status}")


def _cmd_verify(screen: "ChatScreen", _arg: str) -> None:
    """Show the verification requirement."""
    agent = screen.kinetic_app.agent
    screen.show_system(f"verification_required = {agent.verification_required}")


def _cmd_evidence(screen: "ChatScreen", _arg: str) -> None:
    """Show verification evidence of the last run."""
    evidence = screen.kinetic_app.agent.verification_evidence
    if evidence is None:
        screen.show_system("Evidence: none")
        return
    lines = [
        f"- changed_files: {evidence.changed_files}",
        f"- commands_run: {evidence.commands_run}",
        f"- test_results: {evidence.test_results}",
        f"- remaining_risks: {evidence.remaining_risks}",
        f"- verified: {evidence.is_verified()}",
    ]
    screen.show_markdown("\n".join(lines))


def _cmd_usage(screen: "ChatScreen", _arg: str) -> None:
    """Show accumulated LLM usage."""
    snapshot = screen.kinetic_app.agent.usage.snapshot()
    screen.show_system(str(snapshot.to_dict()))


def _cmd_config(screen: "ChatScreen", _arg: str) -> None:
    """Show the active configuration."""
    from kinetic_sdk.cli import main as cli_main

    config = cli_main.load_config() or {}
    screen.show_markdown("```json\n" + json.dumps(config, indent=2, default=str) + "\n```")


def _cmd_model(screen: "ChatScreen", arg: str) -> None:
    """Switch the model: `/model <name>` (manual) or `/model auto` (route)."""
    if not arg:
        screen.show_system(f"model: {screen.kinetic_app.agent.llm.model}")
        return
    if arg.strip().lower() == "auto":
        screen.kinetic_app.route_task("")
        return
    screen.set_model(arg.strip())


def _cmd_models(screen: "ChatScreen", _arg: str) -> None:
    """List known models and the active one."""
    from kinetic_sdk.cli import main as cli_main

    presets = str(cli_main.get_config("models", ""))
    current = str(screen.kinetic_app.agent.llm.model)
    screen.show_markdown(f"**current:** `{current}`\n\n`/model <name>` to switch.\n\n{presets or 'no preset list configured'}")


def _cmd_compact(screen: "ChatScreen", _arg: str) -> None:
    """Force a context compaction now."""
    try:
        screen.force_compact()
    except Exception as exc:  # noqa: BLE001 - show the real failure
        screen.show_error(f"compact failed: {exc}")


def _cmd_sessions(screen: "ChatScreen", _arg: str) -> None:
    """List saved sessions (use `/session <id>` to open one)."""
    sessions = screen.list_sessions()
    if not sessions:
        screen.show_system("no saved sessions yet")
        return
    lines = ["**sessions**", ""]
    for info in sessions[:15]:
        lines.append(f"- `{info.id}` — {info.message_count} msgs, {info.updated_at[:19]}")
    lines.append("")
    lines.append("open with `/session <id>`")
    screen.show_markdown("\n".join(lines))


def _cmd_session(screen: "ChatScreen", arg: str) -> None:
    """Open a session: `/session <id>`."""
    if not arg:
        screen.show_system("usage: /session <id>")
        return
    screen.switch_session(arg)


def _cmd_agents(screen: "ChatScreen", _arg: str) -> None:
    """Show the current (single) agent."""
    agent = screen.kinetic_app.agent
    model = str(getattr(agent.llm, "model", "?"))
    screen.show_markdown(
        f"**agent:** default (single-agent runtime)\n\n**model:** {model}\n\n"
        "Delegation runs sub-agents with `delegate`; there is no multi-identity UI channel."
    )


def _cmd_tools(screen: "ChatScreen", _arg: str) -> None:
    """List the tools registered on the agent."""
    schemas = screen.kinetic_app.agent.tool_schemas()
    if not schemas:
        screen.show_system("no tools registered")
        return
    lines = ["**tools**", ""]
    for schema in schemas:
        name = schema.get("name", "?")
        description = schema.get("description", "").strip().splitlines()
        desc = description[0][:120] if description else ""
        lines.append(f"- `{name}` — {desc}")
    screen.show_markdown("\n".join(lines))


def _cmd_cost(screen: "ChatScreen", _arg: str) -> None:
    """Show the accumulated cost (USD)."""
    snapshot = screen.kinetic_app.agent.usage.snapshot()
    screen.show_system(f"cost: ${snapshot.cost_usd:.6f} · tokens: {snapshot.input_tokens + snapshot.output_tokens}")


def _cmd_skills(screen: "ChatScreen", _arg: str) -> None:
    """List discoverable skills from <cwd>/.kinetic/skills."""
    from kinetic_sdk.skills.loader import FileSystemSkillLoader

    root = Path.cwd() / ".kinetic" / "skills"
    if not root.is_dir():
        screen.show_system("no skills directory (cwd/.kinetic/skills)")
        return
    try:
        skills = FileSystemSkillLoader(str(root)).discover()
    except Exception as exc:  # noqa: BLE001 - surface scanning problems
        screen.show_error(f"skill scan failed: {exc}")
        return
    if not skills:
        screen.show_system("no skills found in cwd/.kinetic/skills")
        return
    lines = ["**skills**", ""]
    for skill in sorted(skills, key=lambda s: s.name):
        lines.append(f"- `{skill.name}` — {skill.description[:100]}")
    screen.show_markdown("\n".join(lines))


def _cmd_connect(screen: "ChatScreen", arg: str) -> None:
    """Configure AI providers: modal, status, profiles, use, disconnect."""
    verb, _, rest = arg.partition(" ")
    verb = (verb or "").strip().lower()
    rest = rest.strip()
    if verb == "status":
        screen.show_connect_status()
    elif verb == "disconnect":
        screen.kinetic_app.disconnect_connection()
    elif verb in ("profiles", "list"):
        manager = screen.kinetic_app.provider_manager()
        profiles = manager.profiles.all()
        if not profiles:
            screen.show_system("no saved provider profiles — use /connect to create one")
            return
        lines = ["**provider profiles**", ""]
        default = manager.profiles.default()
        for p in profiles:
            marker = " *" if default is not None and p.name == default.name else ""
            fav = " ★" if p.favorite else ""
            lines.append(f"- `{p.name}`{marker} — {p.provider} · {p.model}{fav}")
        lines.append("")
        lines.append("activate with `/connect use <name>`")
        screen.show_markdown("\n".join(lines))
    elif verb in ("use", "switch"):
        if not rest:
            screen.show_system("usage: /connect use <name>")
            return
        screen.kinetic_app.activate_profile(rest)
    else:
        screen.open_connect()


def _cmd_palette(screen: "ChatScreen", _arg: str) -> None:
    """Open the command palette (Ctrl+P)."""
    screen.kinetic_app.open_palette()


def _cmd_trace(screen: "ChatScreen", arg: str) -> None:
    """Show the execution trace of a run (`/trace [run_id]`)."""
    store = screen.kinetic_app.trace_store
    payload = store.get(arg.strip()) if arg.strip() else store.last()
    if payload is None:
        screen.show_system("no execution trace yet — run a task first")
        return
    from kinetic_sdk.observability.execution_trace import render_trace_markdown

    screen.show_markdown(render_trace_markdown(payload))


def _cmd_mcp(screen: "ChatScreen", _arg: str) -> None:
    """List MCP servers from <cwd>/.kinetic/mcp.json."""
    from kinetic_sdk.mcp import MCPServerConfig, MCPServerRegistry
    from kinetic_sdk.secret import SecretRegistry

    path = _project_dir(screen) / "mcp.json"
    if not path.exists():
        screen.show_system("no mcp config (cwd/.kinetic/mcp.json)")
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        servers = payload if isinstance(payload, list) else payload.get("servers", [])
    except (OSError, json.JSONDecodeError) as exc:
        screen.show_error(f"mcp config unreadable: {exc}")
        return
    registry = MCPServerRegistry(secrets=SecretRegistry())
    for entry in servers:
        name = entry.get("name")
        if not name:
            continue
        if entry.get("url"):
            registry.register(name, MCPServerConfig.sse(entry["url"], entry.get("headers") or {}))
        else:
            registry.register(
                name,
                MCPServerConfig.stdio(
                    entry.get("command", "true"),
                    entry.get("args") or [],
                    entry.get("env") or {},
                ),
            )
    if not registry.registered_names():
        screen.show_system("mcp.json has no servers")
        return
    lines = ["**mcp servers**", ""]
    for name in registry.registered_names():
        lines.append(f"- `{name}`")
    screen.show_markdown("\n".join(lines))


def run_slash(screen: "ChatScreen", text: str) -> bool:
    """Dispatch a slash command; returns True if *text* was a command."""
    if not text.startswith("/"):
        return False
    name, _, arg = text.partition(" ")
    handler = SLASH_COMMANDS.get(name.lower())
    if handler is None:
        screen.show_error(f"unknown command {name!r} — /help for a list")
        return True
    handler(screen, arg.strip())
    return True


SLASH_COMMANDS: dict[str, Handler] = {
    "/connect": _cmd_connect,
    "/palette": _cmd_palette,
    "/trace": _cmd_trace,
    "/help": _cmd_help,
    "/exit": _cmd_exit,
    "/quit": _cmd_exit,
    "/reset": _cmd_reset,
    "/clear": _cmd_clear,
    "/diff": _cmd_diff,
    "/plan": _cmd_plan,
    "/verify": _cmd_verify,
    "/evidence": _cmd_evidence,
    "/usage": _cmd_usage,
    "/config": _cmd_config,
    "/model": _cmd_model,
    "/models": _cmd_models,
    "/compact": _cmd_compact,
    "/sessions": _cmd_sessions,
    "/session": _cmd_session,
    "/agents": _cmd_agents,
    "/tools": _cmd_tools,
    "/cost": _cmd_cost,
    "/skills": _cmd_skills,
    "/mcp": _cmd_mcp,
}

SLASH_COMMAND_NAMES = sorted(SLASH_COMMANDS)