"""Static web UI serving helpers for the agent server.

MIME typing and a traversal-safe path resolver for the files served by
``AgentServer`` when a ``static_dir`` is configured. Static assets are
intentionally served without authentication (inert HTML/JS/CSS); every API
endpoint keeps its auth gate.
"""

from __future__ import annotations

from pathlib import Path

#: Content types for static files served from ``static_dir``.
MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".eot": "application/vnd.ms-fontobject",
    ".txt": "text/plain; charset=utf-8",
    ".map": "application/json; charset=utf-8",
}


def content_type(path: Path) -> str:
    """Content-Type for a static file's suffix, falling back to octet-stream."""
    return MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def resolve_static_path(root: Path, relative: str) -> Path | None:
    """Resolve *relative* inside *root*; ``None`` if off/traversal/absent.

    Uses ``realpath`` + containment so ``../``-style escapes or absolute paths
    outside the root cannot leak host files.
    """
    root = root.resolve()
    try:
        candidate = (root / relative).resolve()
    except (OSError, ValueError):
        return None
    if candidate != root and root not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate