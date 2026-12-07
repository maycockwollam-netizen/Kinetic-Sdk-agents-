# Kinetic Agent SDK

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular Python SDK and command-line agent for building tool-calling AI applications. Kinetic supports sync and async agents, provider-neutral LLM clients, secure tool permissions, memory, MCP, subagents, observability, and workspace operations.

## Features

- **Flexible agents** — synchronous and asynchronous agent loops with streaming
- **Tool calling** — terminal, files, git, memory, todo, codebase mapping, MCP, and custom tools
- **Safe by default** — deny-by-default permissions, confirmation hooks, and secret redaction
- **Provider-neutral** — use LiteLLM or implement the `LLMClient` interface
- **Production-ready primitives** — retries, timeouts, context compaction, usage tracking, and OpenTelemetry
- **Extensible** — plugins, skills, agent profiles, subagents, and MCP clients/servers
- **CLI included** — interactive chat and one-shot coding tasks

## Requirements

- Python 3.10+
- An API key for a supported LiteLLM provider (optional for offline/mock usage)

## Installation

Install the SDK and development tools:

```bash
python -m pip install -e ".[dev]"
```

To use LiteLLM providers:

```bash
python -m pip install -e ".[dev,llm]"
```

Optional extras:

```bash
pip install -e ".[tokens]"    # Real tokenizer support
pip install -e ".[browser]"   # Browser tools
pip install -e ".[otel]"      # OpenTelemetry export
pip install -e ".[memory]"    # LiteLLM memory dependencies
pip install -e ".[dev,llm]"   # Development and LLM dependencies
```

## Quick Start

```python
from kinetic_sdk.agent import Agent
from kinetic_sdk.llm.client import LiteLLMClient
from kinetic_sdk.security.policy import AllowListPolicy
from kinetic_sdk.tool.base import Tool, ToolResult


class EchoTool(Tool):
    name = "echo"
    description = "Echo a message"
    parameters = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
    }

    def execute(self, message: str) -> ToolResult:
        return ToolResult(output=message)


llm = LiteLLMClient(model="gpt-4o", api_key="YOUR_API_KEY")
agent = Agent(
    llm=llm,
    tools=[EchoTool()],
    permission_policy=AllowListPolicy(always_allow=["echo"]),
)

print(agent.run("Echo back: hello"))
```

For a runnable offline example:

```bash
python examples/01_quickstart.py
```

More examples are available in [`examples/`](examples).

## CLI

After installation, the `kinetic` command is available:

```bash
kinetic init
kinetic run "Explain this repository"
kinetic chat
kinetic verify
kinetic version
kinetic --help
```

`gow` is an alias for `kinetic`: run `gow` with no arguments to start the
interactive TUI chat (opencode-style), or `gow run "..."` for a one-shot task.

Configure a model or API key:

```bash
kinetic config --set model=gpt-4o
kinetic config --set api_key=YOUR_API_KEY
kinetic config --set base_url=https://api.example.com
kinetic config --get model
```

Or provide values per command:

```bash
kinetic run "Fix the failing tests" --model gpt-4o --api-key YOUR_API_KEY --safe --stream
```

Useful CLI options:

- `--safe` — use a confirmation-oriented deny-by-default policy
- `--yes` — automatically confirm permission prompts
- `--stream` — stream text output
- `--verify` — require verification evidence
- `--base-url` — use an OpenAI-compatible API endpoint

Project settings are stored in `.kinetic/project.json`. Global CLI settings are stored in `~/.kinetic/config.json`.

## Security

- Tools are denied by default unless explicitly allowed
- Use `PermissivePolicy` only in controlled development environments
- Sensitive values are redacted from tool inputs, outputs, logs, and observations
- Never commit API keys or credentials
- Prefer environment variables or the local CLI configuration for secrets

Example:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
kinetic run "Review the current changes" --safe
```

## Browser Tool

`BrowserTool` controls headless pages via Playwright (optional `[browser]`
extra). Install the Python package and the Chromium binary:

```bash
pip install -e ".[browser]"
python -m playwright install chromium
```

Actions: `navigate`, `click`, `type`, `scroll`, `press`, `hover`,
`select_option`, `back`, `forward`, `reload`, `get_text`, `wait`,
`wait_for_navigation`, `evaluate`, `network_block`, `screenshot`,
`snapshot`, `get_accessibility_tree`, `wait_for_selector`,
`get_console_logs`, `get_network_requests`, `export_har`, `get_storage_state`,
`describe_page`, `annotate_som`, `click_label`, `click_at`, `visual_verify`
(vision-driven actions — see below),
`set_cookies`, `persist_session`, `load_session` (encrypted session
persistence via the optional `[crypto]` extra — Fernet, key from a secret
registry, never written in plaintext), plus multi-tab management
(`new_tab`, `switch_tab`, `close_tab`, `list_tabs`),
`get_downloads` and `save_download_to_workspace` (streams a recorded
download into the workspace through its `resolve()` boundary).

`evaluate` refuses JavaScript that touches cookies, local/session storage or
the network (a coarse denylist — page content is untrusted). `network_block`
aborts requests matching the given URL globs. `get_storage_state` /
`set_cookies` round-trip cookies/session state in memory (the SDK never
writes cookies to disk).

Vision-driven actions (require `BrowserTool(vision_llm=<LLMClient>)` — the
client translation already forwards base64 image blocks, so any multimodal
model works):

- **`describe_page(task)`** — read the current screenshot and answer a question.
- **`annotate_som()`** — the SDK runs its own JS to number every interactive
  element with an overlay `[1] [2] …` (tagging each with `data-md-click-index`)
  and returns the numbered screenshot + a map, so the model says "click 12";
  **`click_label(index)`** then hits that element *exactly* via the data
  attribute — no selector guessing.
- **`click_at(x, y)`** — click raw pixel coordinates (canvas/games/maps where
  CSS selectors can't reach).
- **`visual_verify(task)`** — screenshot → ask the vision model YES/NO that a
  change happened, retrying with backoff until confirmed (pairs with the
  self-healing retries).

**Token & structure controls** (all vision actions):
- Screenshots default to **JPEG** (`jpeg=`, `quality=`) instead of PNG to cut
  token cost; `selector=` zooms one element and `clip=` a sub-region for crisp
  small text.
- `reference_image=` (base64) attaches an earlier screenshot so the model can
  compare **before/after** in one turn.
- `json=true` (or `schema=`) forces the model to answer with **one JSON value**,
  parsed + validated against the JSON Schema, so agents get structured data
  (field lists, button states, read text) instead of prose.

### Orchestration (Vision Engine)

High-level loop `observe → understand/ground → act → verify → recover`:

- **`observe_page`** — a structured observation of the active tab (URL, title,
  viewport, bounded accessibility tree, current SoM). Screenshots are only
  captured on demand (`screenshot=true`) and kept in `metadata`, never in the
  text output, so callers that just need DOM facts pay no token cost.
- **`verify_action`** — post-action check classified `SUCCESS` / `FAILURE` /
  `UNCERTAIN` / `TIMEOUT`. With a `selector` it's a deterministic vision-free
  DOM check (`expect: present|absent`); otherwise it classifies the vision
  model's YES/NO reply (`SUCCESS`/`FAILURE`) or `UNCERTAIN`; a vision-call
  failure is reported `TIMEOUT`.
- **`vision_action`** — take a natural-language target, fresh-annotate the
  active tab, have the vision model return a validated SoM label + action as
  JSON, ground it (label must exist, element attached/visible/enabled), act
  with a bounded interactive call, and optionally `verify`. Invalid or
  unverifiable targets are refused — the loop is bounded (never unbounded).

### Sandbox & navigation policy

- `BrowserTool(sandbox_mode=...)`: `preferred` (default: try Docker CDP, else
  local), `required` (**fail closed**: refuse to run an unsandboxed local
  browser when the Docker CDP sandbox is unavailable), `local`.
- SoM state is **per-tab** with a generation id; navigation invalidates it and
  `click_label` refuses stale/detached/hidden/disabled/ambiguous targets.
- `navigate` is policy-checked: `http`/`https`/`file` only; private / loopback /
  link-local / `*.local` hosts are refused; `javascript:`/`data:` are blocked.

### Network egress control

- **`NetworkPolicy`** (default `security_mode="restricted"`, fail-closed) is
  enforced at the **network boundary** via Playwright route interception —
  every main-frame / subresource / XHR / popup / iframe / redirect request is
  evaluated, not just the initial navigate URL.
  - Allowed/blocked **domains**, allowed **schemes** (`http`/`https`).
  - **Private / loopback / link-local / reserved / multicast / IPv6 / cloud
    metadata** hosts are refused (`block_private`).
  - Top-level `navigate` additionally **resolves DNS** to catch DNS-rebinding
    (a hostname resolving to a private address is refused; fails closed when
    resolution fails and `fail_closed` is set).
  - `network_block(patterns)` adds `fnmatch` URL blocks on top of the policy.
  - Routing/policy errors **fail closed**: an exception while evaluating a
    request aborts it rather than silently continuing.
- **`file://` is allowlisted**: only reachable when the canonical realpath is
  under a configured `allowed_file_roots` (traversal, encoded traversal and
  symlink escapes are refused). No roots => all `file://` blocked.
- **Traceability**: blocked request/navigation/download events are recorded in
  `tool._security_events` (with `event_id`/`tab_id`/`resource_type`/
  `decision`/`reason`/`url`/`timestamp`, **capped at 2000** so the log never
  grows unbounded); ALLOWED requests are summarised in the bounded aggregate
  `tool._request_telemetry` map (per resource type) — never per-request
  records, never secrets/credentials.

### WebSocket status
`ws://`/`wss://` remain **blocked by policy** (enforced in `_egress_reason`).
Playwright's route API does not give trustworthy pre-connect control over
WebSocket handshakes/destinations, so they are kept fail-closed rather than
opened without the same DNS/IP guarantees as HTTP.

### Performance
The route handler is O(1) per request (scheme/domain/IP-string checks, no DNS
in the hot path) and allowed requests only bump a counter, so interception
keeps a low constant overhead per request.

### Controlled egress proxy (connection-level enforcement)

To close the DNS-rebinding gap at the **connection** layer (the URL-level
`page.route` boundary cannot stop Chromium resolving a hostname to a private IP
at connect time), pass a `kinetic_sdk.browser.egress.ControlledEgressProxy` and
`BrowserTool(egress_proxy=...)`:

- The proxy is the single place the actual TCP connection is opened: Chromium
  sends `CONNECT` (TLS) / absolute-form HTTP through it; the proxy resolves
  the hostname itself, validates **all** resolved IPv4+IPv6 addresses against
  the `NetworkPolicy` (refusing private/loopback/link-local/metadata and
  **mixed public/private** answers), and only connects to the validated peer.
- **Fail closed**: a proxy that cannot start, is not ready, or a DNS/IP
  validation failure aborts the connection/launch — there is no direct-network
  fallback. The proxy is resolved **before** Playwright is even started.
- **TLS is preserved**: CONNECT relays raw bytes — no MITM, no fake CA, no
  weakening of certificate verification.
- With a proxy configured, the URL-level `page.route` interception is disabled
  (Playwright cannot deliver responses through an HTTP proxy); top-level
  `navigate` still applies `_validate_navigation` before `goto`.

**Evidence & limitations** (honest):
- Connection-level enforcement unit-tested (resolver, private/IPv6/metadata,
  mixed/DNS-fail closed, connect reject) and verified against **real Chromium
  over a CONNECT TLS tunnel** (peer IP recorded). Each integration test passes
  individually.
- Absolute-form **plain-HTTP** through the proxy works at the socket level but
  has a Chromium keep-alive edge case; the security-critical HTTPS/CONNECT path
  is the verified flow. Docker CDP is not verified (no daemon); OTel exporter
  not wired (in-memory events only).

### Downloads & observability

- **Download policy** (`BrowserTool(download_policy=DownloadPolicy(...))`):
  allow/deny by extension, max file size, and a retention cap. Downloads are
  never written to the host on their own — only copied into the workspace via
  `save_download_to_workspace` (which enforces `workspace.resolve`
  containment + rejects blocked downloads); temp files are cleaned up on
  `close()`. Downloaded files are never executed.
- **Observability**: every result carries `action_id`/`action_type`/`tab_id`/
  `started_at`/`duration_ms`/`status`/`error_category` metadata — no secrets,
  cookies or auth data. Popups opened by a page become their own isolated
  tab (own state).

Interactive actions (`click`, `type`, `hover`, `select_option`) are
**self-healing**: on a transient timeout/selector-not-found they re-wait with
a growing backoff (default 3 retries, tunable via `retries`), keeping the
same selector — never guessing a different element. Non-retryable failures
(strict-locator violations, input errors) surface immediately.

Sandboxing: pass a `DockerWorkspace` (in `exec` mode) to the constructor and
the tool attempts to launch the browser *inside that container* and connect
over CDP, so navigation runs in the sandbox. If the container lacks Chromium
or is unreachable, it falls back to a local headless browser — the effective
mode is exposed as `tool.launch_mode` (`"local"` or `"docker-cdp"`). A
crashed/closed page or browser is auto-recovered on the next action.

## Testing

```bash
python -m pytest -q
python -m ruff check kinetic_sdk
python -m mypy kinetic_sdk
```

Integration tests that call real providers require an API key and are not run by default.

## Documentation

- [`CHANGELOG.md`](CHANGELOG.md) — release changes
- [`AGENTS.md`](AGENTS.md) — repository-specific agent guidance
- [`docs/`](docs) — benchmark and baseline documentation
- [`examples/`](examples) — runnable SDK examples
- [`benchmarks/`](benchmarks) — benchmark tasks and evaluation fixtures

## License

MIT — see [`LICENSE`](LICENSE).
