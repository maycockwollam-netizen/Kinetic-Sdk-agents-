"""File-backed secret storage for the KINETIC CLI.

API keys are deliberately kept **out** of ``config.json`` — that file is the
ordinary, shareable config (and could end up committed). Credentials go into
a separate user-only file (``~/.kinetic/secrets.json``, mode ``0600``), the
same pattern as ``~/.netrc`` / ``~/.aws/credentials``.

Trade-offs (documented, not hidden):

* Plaintext at rest; confidentiality comes from ``0600`` permissions on a
  user-only directory. There is no keyring/OS-credential backend yet.
* Env vars remain a safe alternative: callers that prefer them never touch
  this file.

The CLI never logs these values and never places them in conversation state;
this module only reads/writes the file.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

CONFIG_DIR = Path.home() / ".kinetic"
SECRETS_FILE = CONFIG_DIR / "secrets.json"


def load_secrets() -> dict[str, str]:
    """Read all stored secrets (non-secret metadata only, no logging here)."""
    if not SECRETS_FILE.exists():
        return {}
    try:
        payload = json.loads(SECRETS_FILE.read_text(encoding="utf-8") or "{}")
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: str(v) for k, v in payload.items() if isinstance(v, str)}


def load_secret(key: str) -> str | None:
    """Return the stored secret for *key*, or ``None``."""
    return load_secrets().get(key)


def save_secret(key: str, value: str) -> Path:
    """Persist *value* under *key* with restrictive file permissions.

    Returns the file path for callers that need it (e.g. to print a location).
    """
    if not isinstance(key, str) or not key:
        raise ValueError("secret key must be a non-empty string")
    secrets = load_secrets()
    secrets[key] = str(value)
    SECRETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SECRETS_FILE.write_text(json.dumps(secrets, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        os.chmod(SECRETS_FILE, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass  # Windows: permissions are best-effort
    return SECRETS_FILE


def delete_secret(key: str) -> bool:
    """Remove one secret; returns whether it existed."""
    secrets = load_secrets()
    if key not in secrets:
        return False
    del secrets[key]
    if secrets:
        SECRETS_FILE.write_text(json.dumps(secrets, indent=2), encoding="utf-8")
    else:
        SECRETS_FILE.unlink(missing_ok=True)
    return True


def keys_have_secret(*keys: str) -> bool:
    """True when at least one key is present (used for non-revealing checks)."""
    secrets = load_secrets()
    return any(k in secrets for k in keys)