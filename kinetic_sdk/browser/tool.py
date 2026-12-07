"""A stateful, optional Playwright browser tool for agent workflows."""

from __future__ import annotations

import base64
import fnmatch
import json
import os
import re
import time
import weakref
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.llm.client import LLMClient, Message
from kinetic_sdk.secret.value import SecretValue
from kinetic_sdk.tool.base import Tool, ToolResult
from kinetic_sdk.tool.validation import validate_value
from kinetic_sdk.workspace.base import WorkspaceBase, WorkspaceError

# CDP port used when launching the browser inside a ``DockerWorkspace``.
_CDP_PORT = 9222

#: Denylist for ``evaluate`` — the tool refuses JS that reaches for cookies,
#: local/session storage, or the network (fetch/XHR/WebSocket/eval). Page
#: content is untrusted, so blocking these is fail-closed by design; it is a
#: coarse guard, not a sandbox.
_FORBIDDEN_JS = re.compile(
    r"\b(document\.)?cookie\b|\blocalStorage\b|\bsessionStorage\b|"
    r"\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\beval\s*\(|"
    r"\bnew\s+Function\b|\bdocument\.write\b",
    re.IGNORECASE,
)

#: Broad route predicate used so ``network_block`` can decide per request.
_ANY_URL = re.compile(".*")

#: Cap on the stringified ``evaluate`` result before truncation kicks in.
_MAX_EVALUATE_CHARS = 100_000

#: Default cap on a ``snapshot`` action's ``body_text``.
_DEFAULT_SNAPSHOT_CHARS = 8_000

#: Default cap on the serialised accessibility tree (bigger than ``snapshot``
#: because the tree is the semantic view agents actually act on).
_DEFAULT_AXTREE_CHARS = 30_000

#: System prompt used when ``describe_page`` asks the vision model to read a
#: screenshot. Kept short; the caller's ``task`` carries the actual question.
_VISION_SYSTEM = (
    "You are a visual observer for a browser agent. Describe the page layout "
    "and UI elements precisely and concisely from the provided screenshot, "
    "focusing on what the agent needs to act on. State uncertainty, don't invent."
)

#: System prompt for ``visual_verify``: a strict yes/no binary check.
_VISION_VERIFY_SYSTEM = (
    "You verify UI state from a screenshot. Answer with exactly one word, "
    "YES or NO, then a one-line note. YES only when the screenshot clearly "
    "shows what was asked; otherwise NO."
)

#: Cap on annotated elements so a big page cannot flood the model/context.
_SOM_MAX_TARGETS = 300

#: Default JPEG quality for vision screenshots (PNG is large; JPEG cuts tokens).
_DEFAULT_JPEG_QUALITY = 70

#: Self-signed script used by ``annotate_som``: numbers interactive elements
#: with an overlay label and tags each element with ``data-md-click-index`` so
#: ``click_label`` can hit it exactly. Written by the SDK (not user JS).
_SOM_SCRIPT = """
(function () {
  var olds = document.querySelectorAll('.md-som-label, [data-md-click-index]');
  for (var i = 0; i < olds.length; i++) {
    olds[i].parentNode.removeChild(olds[i]);
  }
  var els = Array.from(document.querySelectorAll(
    'a[href], button, input:not([type=hidden]), select, textarea, ' +
    '[role=button], [role=link], [role=tab], [contenteditable=true]'
  ));
  var out = [];
  var seen = new Set();
  var index = 0;
  for (var i = 0; i < els.length; i++) {
    var el = els[i];
    if (seen.has(el)) continue;
    seen.add(el);
    var style = window.getComputedStyle(el);
    var rect = el.getBoundingClientRect();
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    if (rect.width < 4 || rect.height < 4) continue;
    if (rect.bottom < 0 || rect.top > window.innerHeight) continue;
    if (index >= %d) break;
    index += 1;
    el.setAttribute('data-md-click-index', String(index));
    var label = document.createElement('div');
    label.className = 'md-som-label';
    label.textContent = String(index);
    label.style.cssText =
      'position:fixed;left:' + rect.left + 'px;top:' + (rect.top - 10) + 'px;' +
      'background:#ff5722;color:#fff;font:bold 12px/16px monospace;' +
      'padding:1px 5px;border-radius:8px;z-index:2147483647;pointer-events:none;';
    document.body.appendChild(label);
    out.push({
      index: index,
      tag: (el.tagName || '').toLowerCase(),
      text: (el.innerText || el.value || '').trim().slice(0, 40),
      type: (el.getAttribute('type') || '').toLowerCase()
    });
  }
  return out;
})()
""" % _SOM_MAX_TARGETS

#: Default number of self-healing retries for interactive actions.
_DEFAULT_RETRIES = 3

#: Backoff (ms) between retries, indexed by attempt number.
_RETRY_BACKOFF_MS = (300, 700, 1_200, 2_000, 3_000)


class BrowserTool(Tool):
    """Control headless Playwright pages through a compact action schema.

    Playwright is imported only when the first action is executed, keeping the
    core SDK dependency-free.

    Sandboxing: when constructed with a :class:`DockerWorkspace` in ``exec``
    mode, the tool *attempts* to launch the browser *inside that container* and
    connect to it over CDP, so page navigation happens inside the sandbox
    rather than on the agent host. If the container lacks a browser binary, is
    unreachable from the agent process, or the CDP handshake fails, it falls
    back to launching a local headless Chromium and records the effective mode
    in :attr:`launch_mode`. For a non-Docker workspace (or ``None``) the
    browser always runs locally.

    Multiple tabs are supported. Each tab is a separate Playwright page; the
    active tab is the one that receives ``navigate``/``click``/``type``/etc.
    A crashed or closed page/browser is detected and re-launched automatically
    on the next action.
    """

    name = "browser"
    description = "Navigate and interact with a headless web page using CSS selectors."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": [
                "navigate", "click", "type", "screenshot", "snapshot",
                "get_console_logs", "get_network_requests", "wait_for_selector",
                "new_tab", "close_tab", "switch_tab", "list_tabs",
                "get_downloads", "scroll", "back", "forward", "reload",
                "get_text", "press", "hover", "select_option", "wait",
                "wait_for_navigation", "save_download_to_workspace",
                "evaluate", "network_block", "get_storage_state", "set_cookies",
                "get_accessibility_tree", "export_har", "persist_session", "load_session",
                "describe_page", "annotate_som", "click_label", "click_at",
                "visual_verify",
            ]},
            "url": {"type": "string"},
            "text": {"type": "string"},
            "task": {"type": "string", "description": "Natural-language question for describe_page / visual_verify to answer from the screenshot."},
            "selector": {"type": "string", "description": "Capture only this element (zoom) instead of the full page."},
            "clip": {"type": "object", "description": "Capture a sub-region: {'x': int, 'y': int, 'width': int, 'height': int}."},
            "jpeg": {"type": "boolean", "description": "Encode the screenshot as JPEG instead of PNG (default true for vision actions, saves tokens)."},
            "quality": {"type": "integer", "minimum": 1, "maximum": 100, "description": "JPEG quality 1-100 (default 70)."},
            "reference_image": {"type": "string", "description": "Base64 of an earlier screenshot to compare against (multi-image before/after)."},
            "json": {"type": "boolean", "description": "Force the vision model to answer with a single JSON value."},
            "schema": {"type": "object", "description": "JSON Schema the parsed answer must satisfy (used with json=true)."},
            "x": {"type": "integer", "minimum": 0, "description": "Pixel x-coordinate for click_at."},
            "y": {"type": "integer", "minimum": 0, "description": "Pixel y-coordinate for click_at."},
            "value": {"type": "string", "description": "Option value to select for select_option."},
            "key": {"type": "string", "description": "Keyboard key to press, e.g. Enter, Tab, Escape."},
            "name": {"type": "string", "description": "Download filename (as listed by get_downloads) to save into the workspace."},
            "ms": {"type": "integer", "minimum": 1, "description": "Milliseconds to wait for the wait action."},
            "js": {"type": "string", "description": "JavaScript to run in the page (network/storage/eval access is blocked)."},
            "patterns": {"type": "array", "items": {"type": "string"},
                         "description": "URL glob patterns to abort with network_block; empty list clears blocking."},
            "cookies": {"type": "array", "items": {"type": "object"},
                        "description": "Cookie objects to apply with set_cookies (as returned by get_storage_state)."},
            "direction": {"type": "string", "enum": ["up", "down", "top", "bottom"],
                          "description": "Scroll direction; up/down use the pixels step, top/bottom jump to the page edges."},
            "pixels": {"type": "integer", "minimum": 1,
                       "description": "Scroll step in CSS pixels for up/down (default 500)."},
            "index": {"type": "integer", "minimum": 0},
            "timeout": {"type": "number", "minimum": 0},
            "retries": {"type": "integer", "minimum": 0, "maximum": 10,
                        "description": "Self-healing retries for interactive actions (click/type/hover/select_option), default 3."},
            "max_chars": {"type": "integer", "minimum": 0, "description": "Optional cap on returned text (snapshot body / accessibility tree)."},
        },
        "required": ["action"],
    }

    def __init__(
        self,
        workspace: WorkspaceBase | None = None,
        *,
        encryption_key: SecretValue | str | bytes | None = None,
        vision_llm: LLMClient | None = None,
    ) -> None:
        self.workspace = workspace
        #: Fernet key for ``persist_session`` / ``load_session``. The caller
        #: sources it from a secret registry; the SDK never stores it to disk.
        self._encryption_key = encryption_key
        #: Optional vision-capable ``LLMClient`` used by ``describe_page`` to
        #: read a screenshot. The SDK's client translation already forwards
        #: base64 image blocks to providers, so any multimodal model works.
        self._vision_llm = vision_llm
        #: index -> {tag, text, type} from the last ``annotate_som`` run.
        self._som_targets: dict[int, dict[str, Any]] = {}
        self._playwright: Any = None
        self._browser: Any = None
        self._pages: list[Any] = []
        self._active_index = 0
        self._console_logs: list[dict[str, str]] = []
        self._network_requests: list[dict[str, Any]] = []
        #: Weak-map of in-flight request object -> start time. Keying by the object
        # (not ``id()``) means aborted requests never leak and a GC-recycled
        # ``id()`` can never be attributed to a different request.
        self._request_started: "weakref.WeakKeyDictionary[Any, float]" = weakref.WeakKeyDictionary()
        self._request_started_wall: "weakref.WeakKeyDictionary[Any, float]" = weakref.WeakKeyDictionary()
        #: Raw per-request data accumulated for the ``export_har`` action.
        self._har_raw: list[dict[str, Any]] = []
        self._downloads: list[dict[str, str]] = []
        #: Parallel to ``_downloads``: the Playwright download objects, held so
        #: ``save_download_to_workspace`` can stream them into the workspace.
        self._download_objects: list[Any] = []
        #: URL patterns aborted by ``network_block`` (``fnmatch`` globs).
        self._block_patterns: list[str] = []
        # "local" | "docker-cdp" — recorded after the first launch.
        self.launch_mode = "local"

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> "BrowserTool":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all pages/browser and stop Playwright (safe to call twice)."""
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._pages = []
        self._active_index = 0
        self._browser = self._playwright = None

    # -- browser/page management --------------------------------------------

    def _start_playwright(self) -> Any:
        if self._playwright is not None:
            return self._playwright
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "BrowserTool requires Playwright. Install it with: "
                "pip install kinetic-agent-sdk[browser]"
            ) from exc
        self._playwright = sync_playwright().start()
        return self._playwright

    def _teardown_browser(self) -> None:
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
        self._browser = None
        self._pages = []
        self._active_index = 0

    def _ensure_browser(self) -> Any:
        """Return a live browser, re-launching it if the current one died."""
        if self._browser is not None:
            try:
                if self._browser.is_connected():
                    return self._browser
            except Exception:
                pass
            self._teardown_browser()
        self._start_playwright()
        browser, mode = self._try_launch_via_workspace()
        if browser is None:
            browser = self._playwright.chromium.launch(headless=True)
            mode = "local"
        self._browser = browser
        self.launch_mode = mode
        return self._browser

    def _try_launch_via_workspace(self) -> tuple[Any, str]:
        """Launch the browser inside a ``DockerWorkspace`` (exec mode) via CDP.

        Returns ``(browser, mode)``. On any failure returns
        ``(None, "local")`` so the caller falls back to a local launch.
        """
        ws = self.workspace
        if ws is None:
            return None, "local"
        try:
            from kinetic_sdk.workspace.docker_workspace import DockerWorkspace
        except Exception:
            return None, "local"
        if not isinstance(ws, DockerWorkspace):
            return None, "local"
        container = ws.container_name
        if not container:
            return None, "local"
        launch_cmd = (
            "nohup chromium --headless=new --no-sandbox "
            f"--remote-debugging-port={_CDP_PORT} "
            "--user-data-dir=/tmp/kinetic-browser-cdp "
            ">/dev/null 2>&1 &"
        )
        result = ws.run_command(launch_cmd, timeout=20)
        if result.exit_code != 0:
            return None, "local"
        ip = self._container_ip(container)
        if not ip:
            return None, "local"
        try:
            browser = self._playwright.chromium.connect_over_cdp(
                f"http://{ip}:{_CDP_PORT}"
            )
        except Exception:
            return None, "local"
        return browser, "docker-cdp"

    @staticmethod
    def _container_ip(container: str) -> str:
        """Return the container's IP address, or ``""`` if it cannot be found."""
        import subprocess

        try:
            proc = subprocess.run(
                [
                    "docker", "inspect", "-f",
                    "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                    container,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception:
            return ""
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()

    def _ensure_active_page(self) -> Any:
        """Return the active page, creating/recovering it as needed."""
        browser = self._ensure_browser()
        if self._pages:
            page = self._pages[self._active_index]
            try:
                if not page.is_closed():
                    return page
            except Exception:
                pass
            # Active page died -> drop it and fall through to create a new one.
            self._pages.pop(self._active_index)
            if self._active_index >= len(self._pages):
                self._active_index = max(0, len(self._pages) - 1)
        page = browser.new_page()
        self._attach_handlers(page)
        self._pages.append(page)
        self._active_index = len(self._pages) - 1
        return page

    def _attach_handlers(self, page: Any) -> None:
        page.on("console", self._record_console)
        page.on("request", self._record_request_start)
        page.on("response", self._record_response)
        page.on("download", self._record_download)
        self._attach_routing(page)

    def _attach_routing(self, page: Any) -> None:
        """Wire the ``network_block`` route handler onto *page* if blocking is on."""
        if not self._block_patterns:
            return
        try:
            page.route(_ANY_URL, self._route_handler)
        except Exception:  # page API may be unavailable on odd backends
            pass

    def _route_handler(self, route: Any) -> None:
        try:
            url = route.request.url
        except Exception:
            url = ""
        blocked = any(fnmatch.fnmatch(url, pattern) for pattern in self._block_patterns)
        if blocked:
            route.abort()
        else:
            route.continue_()

    def _record_console(self, message: Any) -> None:
        self._console_logs.append({"type": message.type, "text": message.text})

    def _record_request_start(self, request: Any) -> None:
        self._request_started[request] = time.monotonic()
        self._request_started_wall[request] = time.time()

    def _record_response(self, response: Any) -> None:
        request = response.request
        started = self._request_started.pop(request, None)
        if started is None:
            started = time.monotonic()
            started_wall = time.time()
        else:
            started_wall = self._request_started_wall.pop(request, time.time())
        duration = round(time.monotonic() - started, 4)
        self._network_requests.append(
            {"url": request.url, "method": request.method, "status": response.status,
             "duration": duration}
        )
        self._har_raw.append({
            "started_wall": started_wall,
            "duration_ms": round(duration * 1000, 2),
            "method": request.method,
            "url": request.url,
            "request_headers": self._safe_headers(request),
            "post_data": self._safe_post_data(request),
            "status": response.status,
            "response_headers": self._safe_headers(response),
        })

    @staticmethod
    def _safe_headers(entity: Any) -> dict[str, str]:
        try:
            headers = entity.headers()
        except Exception:
            return {}
        return headers if isinstance(headers, dict) else {}

    @staticmethod
    def _safe_post_data(request: Any) -> str | None:
        try:
            data = request.post_data
        except Exception:
            return None
        return data if isinstance(data, str) and data else None

    def _har_dict(self) -> dict[str, Any]:
        """Build a HAR 1.2 document from the accumulated network log.

        Bodies are deliberately not captured (memory + sensitive data);
        headers, query strings and timing are included.
        """
        entries: list[dict[str, Any]] = []
        for raw in self._har_raw:
            parsed = urlparse(raw["url"])
            entries.append({
                "startedDateTime": datetime.fromtimestamp(
                    raw["started_wall"], timezone.utc
                ).isoformat(),
                "time": raw["duration_ms"],
                "request": {
                    "method": raw["method"],
                    "url": raw["url"],
                    "httpVersion": "HTTP/1.1",
                    "headers": [
                        {"name": name, "value": value}
                        for name, value in raw["request_headers"].items()
                    ],
                    "queryString": [
                        {"name": name, "value": value[0] if len(value) == 1 else value}
                        for name, value in parse_qs(parsed.query).items()
                    ],
                    "postData": (
                        {"text": raw["post_data"]} if raw["post_data"] is not None else None
                    ),
                },
                "response": {
                    "status": raw["status"],
                    "statusText": "",
                    "httpVersion": "HTTP/1.1",
                    "headers": [
                        {"name": name, "value": value}
                        for name, value in raw["response_headers"].items()
                    ],
                    "content": {"size": self._content_size(raw["response_headers"])},
                    "redirectURL": "",
                },
                "cache": {},
                "timings": {
                    "blocked": -1, "dns": -1, "connect": -1, "send": 0,
                    "wait": raw["duration_ms"], "receive": 0, "ssl": -1,
                },
            })
        return {
            "log": {
                "version": "1.2",
                "creator": {"name": "kinetic-browser", "version": "1.0"},
                "entries": entries,
            }
        }

    @staticmethod
    def _content_size(headers: dict[str, str]) -> int:
        for key in ("content-length", "Content-Length"):
            value = headers.get(key)
            if value:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return -1
        return -1

    def _record_download(self, download: Any) -> None:
        try:
            filename = download.suggested_filename
        except Exception:
            filename = ""
        self._downloads.append({"filename": filename})
        self._download_objects.append(download)

    # -- action dispatch -----------------------------------------------------

    def execute(self, action: str, **params: Any) -> ToolResult:  # type: ignore[override]
        """Run one browser action, recovering once from a crash/close."""
        try:
            return self._execute_once(action, params)
        except ImportError:
            raise
        except Exception as exc:
            if self._recover():
                try:
                    return self._execute_once(action, params)
                except Exception as exc2:
                    return ToolResult(
                        error=f"browser {action} failed after recovery: "
                              f"{type(exc2).__name__}: {exc2}"
                    )
            return ToolResult(
                error=f"browser {action} failed: {type(exc).__name__}: {exc}"
            )

    def _recover(self) -> bool:
        self._teardown_browser()
        try:
            self._ensure_browser()
            return True
        except Exception:
            return False

    def _execute_once(self, action: str, params: dict[str, Any]) -> ToolResult:
        if action == "save_download_to_workspace":
            return self._save_download(params)
        if action == "export_har":
            return ToolResult(output=self._har_dict())
        if action in ("new_tab", "close_tab", "switch_tab", "list_tabs", "get_downloads"):
            return self._tab_action(action, params)
        page = self._ensure_active_page()
        if action == "navigate":
            url = self._required_string(params, "url")
            page.goto(url)
            return ToolResult(output=f"navigated to {url}")
        if action == "click":
            selector = self._required_string(params, "selector")
            retries = self._interact_with_retry(
                page, lambda: page.click(selector, timeout=self._timeout(params)), params
            )
            return ToolResult(output=f"click completed{self._retry_suffix(retries)}")
        if action == "type":
            selector = self._required_string(params, "selector")
            text = self._required_string(params, "text")
            retries = self._interact_with_retry(
                page, lambda: page.fill(selector, text, timeout=self._timeout(params)), params
            )
            return ToolResult(output=f"text entered{self._retry_suffix(retries)}")
        if action == "screenshot":
            image = page.screenshot(type="png")
            return ToolResult(
                output="screenshot captured",
                metadata={"image_base64": base64.b64encode(image).decode("ascii"),
                          "media_type": "image/png"},
            )
        if action == "snapshot":
            return self._snapshot(page, params)
        if action == "get_console_logs":
            return ToolResult(output=list(self._console_logs))
        if action == "get_network_requests":
            return ToolResult(output=list(self._network_requests))
        if action == "get_accessibility_tree":
            return self._accessibility_tree(page, params)
        if action == "wait_for_selector":
            page.wait_for_selector(
                self._required_string(params, "selector"), timeout=self._timeout(params)
            )
            return ToolResult(output="selector found")
        if action == "scroll":
            return self._scroll(page, params)
        if action == "back":
            page.go_back()
            return ToolResult(output="navigated back")
        if action == "forward":
            page.go_forward()
            return ToolResult(output="navigated forward")
        if action == "reload":
            page.reload()
            return ToolResult(output="page reloaded")
        if action == "get_text":
            return ToolResult(
                output=page.inner_text(self._required_string(params, "selector"))
            )
        if action == "press":
            key = self._required_string(params, "key")
            page.keyboard.press(key)
            return ToolResult(output=f"pressed {key}")
        if action == "hover":
            selector = self._required_string(params, "selector")
            retries = self._interact_with_retry(page, lambda: page.hover(selector), params)
            return ToolResult(output=f"hovered{self._retry_suffix(retries)}")
        if action == "select_option":
            selector = self._required_string(params, "selector")
            value = self._required_string(params, "value")
            retries = self._interact_with_retry(
                page, lambda: page.select_option(selector, value), params
            )
            return ToolResult(output=f"option selected{self._retry_suffix(retries)}")
        if action == "wait":
            ms = params.get("ms")
            if not isinstance(ms, int) or isinstance(ms, bool) or ms <= 0:
                raise ValueError("ms must be a positive integer")
            page.wait_for_timeout(ms)
            return ToolResult(output=f"waited {ms}ms")
        if action == "wait_for_navigation":
            page.wait_for_load_state("load", timeout=self._timeout(params))
            return ToolResult(output="page load completed")
        if action == "evaluate":
            return self._evaluate(page, params)
        if action == "network_block":
            return self._network_block(params)
        if action == "get_storage_state":
            return ToolResult(output=page.context.storage_state())
        if action == "set_cookies":
            cookies = params.get("cookies")
            if not isinstance(cookies, list) or not cookies:
                raise ValueError("cookies must be a non-empty list of cookie objects")
            page.context.add_cookies(cookies)
            return ToolResult(output=f"set {len(cookies)} cookie(s)")
        if action == "persist_session":
            return self._persist_session(page, params)
        if action == "load_session":
            return self._load_session(page, params)
        if action == "describe_page":
            return self._describe_page(page, params)
        if action == "annotate_som":
            return self._annotate_som(page, params)
        if action == "click_label":
            return self._click_label(page, params)
        if action == "click_at":
            return self._click_at(page, params)
        if action == "visual_verify":
            return self._visual_verify(page, params)
        return ToolResult(error=f"unsupported browser action: {action!r}")

    def _evaluate(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Run *js* in the page, refusing code that touches cookies/storage/network."""
        js = self._required_string(params, "js")
        forbidden = _FORBIDDEN_JS.search(js)
        if forbidden:
            raise ValueError(
                f"evaluate blocked: expression matches forbidden pattern "
                f"{forbidden.group(0)!r} (cookie/storage/network access is not allowed)"
            )
        return ToolResult(output=self._stringify(page.evaluate(js)))

    @staticmethod
    def _stringify(value: Any) -> str:
        """Render an ``evaluate`` result as a bounded string for the model."""
        if isinstance(value, str):
            text = value
        else:
            try:
                text = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(value)
        if len(text) > _MAX_EVALUATE_CHARS:
            text = text[:_MAX_EVALUATE_CHARS] + "...(truncated)"
        return text

    def _network_block(self, params: dict[str, Any]) -> ToolResult:
        patterns = params.get("patterns", [])
        if not isinstance(patterns, list):
            raise ValueError("patterns must be a list of URL patterns")
        non_strings = [p for p in patterns if not isinstance(p, str)]
        if non_strings:
            raise ValueError("patterns must be strings")
        clean = [p for p in patterns if p]
        self._block_patterns = list(clean)
        for page in self._pages:
            self._attach_routing(page)
        if clean:
            return ToolResult(output=f"blocking {len(clean)} pattern(s)")
        return ToolResult(output="network blocking cleared")

    def _save_download(self, params: dict[str, Any]) -> ToolResult:
        """Stream a recorded download into the workspace under its filename.

        Path containment is enforced by :meth:`WorkspaceBase.resolve` — the
        same boundary FileTool relies on. Backends without local path
        resolution (Docker/remote workspaces) fail closed with a clear error
        instead of touching the host filesystem.
        """
        name = self._required_string(params, "name")
        matched = next(
            (i for i, meta in enumerate(self._downloads)
             if meta.get("filename") == name),
            None,
        )
        if matched is None:
            return ToolResult(
                error=f"no download named {name!r}; list downloads first with get_downloads"
            )
        if self.workspace is None:
            return ToolResult(error="no workspace configured; cannot save downloads")
        try:
            host_path = self.workspace.resolve(name)
        except (WorkspaceError, ValueError) as exc:
            return ToolResult(error=f"cannot save download into workspace: {exc}")
        os.makedirs(os.path.dirname(host_path), exist_ok=True)
        try:
            self._download_objects[matched].save_as(host_path)
        except Exception as exc:
            return ToolResult(error=f"failed to save download: {exc}")
        return ToolResult(output=f"saved download to {name}")

    def _fernet(self) -> Any:
        """A Fernet encryptor from the configured key (lazy, optional dep)."""
        try:
            from cryptography.fernet import Fernet
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ValueError(
                "session encryption requires the [crypto] extra (cryptography)"
            ) from exc
        key = self._encryption_key
        if key is None:
            raise ValueError(
                "no encryption key configured; pass encryption_key= to BrowserTool"
            )
        if isinstance(key, SecretValue):
            key = key.reveal()
        if isinstance(key, str):
            key = key.encode()
        return Fernet(key)

    def _persist_session(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Encrypt the page's storage state and write it into the workspace."""
        name = self._required_string(params, "name")
        if self.workspace is None:
            return ToolResult(error="no workspace configured; cannot persist a session")
        state = page.context.storage_state()
        try:
            payload = json.dumps(state, ensure_ascii=False, default=str).encode("utf-8")
            token = self._fernet().encrypt(payload).decode("ascii")
        except (TypeError, ValueError, RuntimeError) as exc:
            return ToolResult(error=f"failed to encrypt session: {exc}")
        try:
            self.workspace.write_text(name, token)
        except WorkspaceError as exc:
            return ToolResult(error=f"failed to write session file: {exc}")
        return ToolResult(output=f"encrypted session saved to {name}")

    def _load_session(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Read, decrypt and restore a persisted session into the page context."""
        name = self._required_string(params, "name")
        if self.workspace is None:
            return ToolResult(error="no workspace configured; cannot load a session")
        try:
            token = self.workspace.read_text(name)
        except WorkspaceError as exc:
            return ToolResult(error=f"failed to read session file: {exc}")
        try:
            payload = self._fernet().decrypt(token.encode("ascii")).decode("utf-8")
            state = json.loads(payload)
        except Exception as exc:
            return ToolResult(error=f"failed to decrypt session: {exc}")
        cookies = state.get("cookies", []) if isinstance(state, dict) else []
        if not isinstance(cookies, list):
            cookies = []
        if cookies:
            page.context.add_cookies(cookies)
        return ToolResult(output=f"restored {len(cookies)} cookie(s) from {name}")

    @staticmethod
    def _vision_message(text: str, images: list[tuple[bytes, str]]) -> list[Message]:
        """A multimodal user turn (text + one or more base64 images).

        ``images`` is a list of ``(image_bytes, media_type)``; the first is the
        "primary" screenshot and the rest are extra blocks (e.g. a before/after
        reference) so a model can compare screenshots in a single turn.
        """
        state = ConversationState()
        first_bytes, first_media = images[0]
        extras = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                },
            }
            for image_bytes, media in images[1:]
        ]
        state.add_user_message_with_image(
            text,
            base64.b64encode(first_bytes).decode("ascii"),
            first_media,
            extra_images=extras or None,
        )
        return state.messages

    def _capture(self, page: Any, params: dict[str, Any]) -> tuple[bytes, str]:
        """Screenshot with JPEG + clip/selector optimisation.

        Returns ``(image_bytes, media_type)``. Defaults to JPEG (far cheaper
        than PNG for token costs) unless ``jpeg=False``. Pass ``selector`` to
        zoom on one element, or ``clip`` ({x,y,width,height}) for a region.
        """
        use_jpeg = bool(params.get("jpeg", True))
        quality = params.get("quality", _DEFAULT_JPEG_QUALITY)
        if (
            not isinstance(quality, int)
            or isinstance(quality, bool)
            or not (0 < quality <= 100)
        ):
            raise ValueError("quality must be an integer between 1 and 100")
        selector = params.get("selector")
        clip = params.get("clip")
        try:
            if isinstance(selector, str) and selector:
                if use_jpeg:
                    return (
                        page.locator(selector).screenshot(type="jpeg", quality=quality),
                        "image/jpeg",
                    )
                return page.locator(selector).screenshot(), "image/png"
            if isinstance(clip, dict) and clip:
                if use_jpeg:
                    return (
                        page.screenshot(clip=clip, type="jpeg", quality=quality),
                        "image/jpeg",
                    )
                return page.screenshot(clip=clip), "image/png"
            if use_jpeg:
                return page.screenshot(type="jpeg", quality=quality), "image/jpeg"
        except Exception as exc:
            raise ValueError(f"screenshot failed: {exc}") from exc
        return page.screenshot(type="png"), "image/png"

    def _vision_screenshots(
        self, page: Any, params: dict[str, Any]
    ) -> list[tuple[bytes, str]]:
        """The capture(s) for a vision turn, plus an optional before/after pair."""
        images = [self._capture(page, params)]
        ref = params.get("reference_image")
        if isinstance(ref, str) and ref:
            images.append((self._decode_image(ref), "image/png"))
        return images

    @staticmethod
    def _decode_image(value: str) -> bytes:
        """Base64 (or data-URI) string -> raw bytes."""
        if value.startswith("data:"):
            value = value.split(",", 1)[1]
        return base64.b64decode(value)

    @staticmethod
    def _json_prompt(task: str, schema: dict[str, Any] | None) -> str:
        if schema is None:
            return task + (
                "\n\nReturn ONLY a valid JSON value, with no prose and no "
                "markdown code fences."
            )
        return (
            task
            + "\n\nReturn ONLY valid JSON matching exactly this JSON Schema:\n"
            + json.dumps(schema, ensure_ascii=False)
            + "\n\nNo prose, no markdown code fences."
        )

    @staticmethod
    def _parse_json_content(
        content: str, schema: dict[str, Any] | None
    ) -> tuple[Any, str | None]:
        """Parse a JSON model answer (stripping markdown fences) and validate."""
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text[:4].lower() == "json":
                text = text[4:].strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, str(exc)
        if schema is not None:
            errors = validate_value(schema, value)
            if errors:
                return None, "; ".join(errors[:4])
        return value, None

    def _describe_page(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Ask the configured vision model to read a screenshot and answer *task*."""
        task = self._required_string(params, "task")
        if self._vision_llm is None:
            return ToolResult(
                error="no vision_llm configured; pass vision_llm= to BrowserTool"
            )
        schema = params.get("schema")
        schema = schema if isinstance(schema, dict) else None
        use_json = bool(params.get("json")) or schema is not None
        prompt = self._json_prompt(task, schema) if use_json else task
        try:
            response = self._vision_llm.chat(
                self._vision_message(prompt, self._vision_screenshots(page, params)),
                system=_VISION_SYSTEM,
            )
        except ValueError as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"vision model failed: {exc}")
        content = response.content or ""
        if use_json:
            parsed, err = self._parse_json_content(content, schema)
            if err:
                return ToolResult(error=f"vision returned invalid JSON: {err}")
            return ToolResult(output=parsed)
        return ToolResult(output=content or "(model returned no description)")

    def _annotate_som(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Number interactive elements with an overlay so vision can click exactly."""
        try:
            targets = page.evaluate(_SOM_SCRIPT)
        except Exception as exc:
            return ToolResult(error=f"annotate_som failed: {exc}")
        if not isinstance(targets, list):
            targets = []
        self._som_targets = {
            t["index"]: t
            for t in targets
            if isinstance(t, dict) and isinstance(t.get("index"), int)
        }
        try:
            image, media = self._capture(page, params)
        except ValueError as exc:
            return ToolResult(error=str(exc))
        return ToolResult(
            output=[self._som_targets[i] for i in sorted(self._som_targets)],
            metadata={
                "image_base64": base64.b64encode(image).decode("ascii"),
                "media_type": media,
                "count": len(self._som_targets),
            },
        )

    def _click_label(self, page: Any, params: dict[str, Any]) -> ToolResult:
        index = params.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index <= 0:
            raise ValueError("index must be a positive integer (see annotate_som)")
        selector = f'[data-md-click-index="{index}"]'
        retries = self._interact_with_retry(
            page, lambda: page.click(selector, timeout=self._timeout(params)), params
        )
        return ToolResult(output=f"clicked label {index}{self._retry_suffix(retries)}")

    def _click_at(self, page: Any, params: dict[str, Any]) -> ToolResult:
        x = params.get("x")
        y = params.get("y")
        if not isinstance(x, int) or isinstance(x, bool) or x < 0:
            raise ValueError("x must be a non-negative integer")
        if not isinstance(y, int) or isinstance(y, bool) or y < 0:
            raise ValueError("y must be a non-negative integer")
        retries = self._interact_with_retry(
            page, lambda: page.mouse.click(x, y), params
        )
        return ToolResult(output=f"clicked at ({x},{y}){self._retry_suffix(retries)}")

    def _visual_verify(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Ask the vision model YES/NO if *task* is now visible, retrying."""
        task = self._required_string(params, "task")
        if self._vision_llm is None:
            return ToolResult(
                error="no vision_llm configured; pass vision_llm= to BrowserTool"
            )
        retries = self._retries(params)
        schema = params.get("schema")
        schema = schema if isinstance(schema, dict) else None
        use_json = bool(params.get("json")) or schema is not None
        prompt = self._json_prompt(task, schema) if use_json else task
        last = ""
        for attempt in range(retries + 1):
            if attempt:
                ms = _RETRY_BACKOFF_MS[min(attempt, len(_RETRY_BACKOFF_MS) - 1)]
                page.wait_for_timeout(ms)
            try:
                response = self._vision_llm.chat(
                    self._vision_message(
                        prompt, self._vision_screenshots(page, params)
                    ),
                    system=_VISION_VERIFY_SYSTEM,
                )
            except ValueError as exc:
                return ToolResult(error=str(exc))
            except Exception as exc:
                return ToolResult(error=f"vision model failed: {exc}")
            last = response.content or ""
            if use_json:
                parsed, err = self._parse_json_content(last, schema)
                if err:
                    return ToolResult(error=f"vision returned invalid JSON: {err}")
                return ToolResult(output=parsed)
            if last.strip().upper().startswith("YES"):
                return ToolResult(output=f"verified{self._retry_suffix(attempt)}")
        return ToolResult(error=f"not verified after {retries} retries: {last}")

    def _scroll(self, page: Any, params: dict[str, Any]) -> ToolResult:
        direction = params.get("direction", "down")
        if direction not in ("up", "down", "top", "bottom"):
            raise ValueError("direction must be one of up/down/top/bottom")
        if direction == "top":
            page.evaluate("window.scrollTo(0, 0)")
            return ToolResult(output="scrolled to top")
        if direction == "bottom":
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            return ToolResult(output="scrolled to bottom")
        pixels = params.get("pixels")
        if pixels is None:
            pixels = 500
        if not isinstance(pixels, (int, float)) or isinstance(pixels, bool) or pixels <= 0:
            raise ValueError("pixels must be a positive number")
        delta = int(pixels) if direction == "down" else -int(pixels)
        page.mouse.wheel(0, delta)
        return ToolResult(output=f"scrolled {direction} {abs(delta)}px")

    def _snapshot(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """A readable text snapshot of the active page (URL + title + body)."""
        url: Any = ""
        title: Any = ""
        body: Any = ""
        for label, getter in (
            ("title", lambda: page.title()),
            ("body", lambda: page.inner_text("body")),
        ):
            try:
                value = getter()
                if label == "title":
                    title = value or ""
                else:
                    body = value or ""
            except Exception:  # noqa: BLE001 - any page API may be unavailable
                pass
        try:
            url = page.url or ""
        except Exception:  # noqa: BLE001
            url = ""
        raw = params.get("max_chars")
        limit = _DEFAULT_SNAPSHOT_CHARS if raw is None else max(0, int(raw))
        body = body.strip()
        truncated = len(body) > limit
        if truncated:
            body = body[:limit] + "...(cut)"
        return ToolResult(
            output={
                "url": url,
                "title": title,
                "body_text": body,
                "truncated": truncated,
            }
        )

    def _accessibility_tree(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Return the Playwright accessibility tree as capped JSON text.

        The tree is the semantic, interaction-ready view of the page (roles +
        accessible names) — far cheaper than a screenshot and easier to act on
        than raw HTML. Access failures degrade to empty output, matching the
        resilience of :meth:`_snapshot`.
        """
        raw = params.get("max_chars")
        limit = _DEFAULT_AXTREE_CHARS if raw is None else max(0, int(raw))
        try:
            tree = page.accessibility.snapshot()
        except Exception:
            tree = None
        if tree is None:
            return ToolResult(output="")
        text = json.dumps(tree, ensure_ascii=False, default=str)
        truncated = len(text) > limit
        if truncated:
            text = text[:limit] + "...(truncated)"
        return ToolResult(output=text)

    def _tab_action(self, action: str, params: dict[str, Any]) -> ToolResult:
        if action == "list_tabs":
            tabs = []
            for i, page in enumerate(self._pages):
                try:
                    tabs.append({"index": i, "url": page.url, "title": page.title(),
                                 "active": i == self._active_index})
                except Exception:
                    tabs.append({"index": i, "url": "", "title": "",
                                 "active": i == self._active_index})
            return ToolResult(output=tabs)
        if action == "new_tab":
            browser = self._ensure_browser()
            page = browser.new_page()
            self._attach_handlers(page)
            self._pages.append(page)
            self._active_index = len(self._pages) - 1
            return ToolResult(output=f"opened tab {self._active_index}")
        if action == "close_tab":
            if not self._pages:
                return ToolResult(error="no open tabs")
            page = self._pages.pop(self._active_index)
            try:
                page.close()
            except Exception:
                pass
            if self._active_index >= len(self._pages):
                self._active_index = max(0, len(self._pages) - 1)
            return ToolResult(output="tab closed")
        if action == "switch_tab":
            index = params.get("index")
            if not isinstance(index, int) or index < 0 or index >= len(self._pages):
                return ToolResult(error=f"tab index out of range: {index!r}")
            self._active_index = index
            return ToolResult(output=f"switched to tab {index}")
        if action == "get_downloads":
            return ToolResult(output=list(self._downloads))
        return ToolResult(error=f"unsupported browser action: {action!r}")

    @staticmethod
    def _required_string(params: dict[str, Any], name: str) -> str:
        value = params.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
        return value

    def _interact_with_retry(
        self, page: Any, callback: Any, params: dict[str, Any]
    ) -> int:
        """Run *callback* (an interactive page action) with self-healing retries.

        Retries keep the same selector and just re-*wait* with a growing
        backoff, so single-page-app renders and transient stalls heal without
        ever guessing a different element (which could click the wrong thing).
        Only selector-not-found/timeout-style failures are retried — strict
        violations and input errors re-raise immediately. Returns the number
        of retries actually used.
        """
        retries = self._retries(params)
        for attempt in range(retries + 1):
            if attempt:
                ms = _RETRY_BACKOFF_MS[min(attempt, len(_RETRY_BACKOFF_MS) - 1)]
                page.wait_for_timeout(ms)
            try:
                callback()
                return attempt
            except Exception as exc:
                if attempt == retries or not BrowserTool._is_retryable(exc):
                    raise
        return retries

    @staticmethod
    def _retries(params: dict[str, Any]) -> int:
        value = params.get("retries", _DEFAULT_RETRIES)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 10:
            raise ValueError("retries must be an integer between 0 and 10")
        return value

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        """True when an interactive failure is a transient selector/timeout."""
        message = str(exc).lower()
        return (
            "timeout" in message
            or "waiting for" in message
            or "element is not" in message
        )

    @staticmethod
    def _retry_suffix(retries: int) -> str:
        return "" if retries == 0 else f" (after {retries} retries)"

    @staticmethod
    def _timeout(params: dict[str, Any]) -> float | None:
        value = params.get("timeout")
        if value is None:
            return None
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError("timeout must be a non-negative number")
        return float(value)
