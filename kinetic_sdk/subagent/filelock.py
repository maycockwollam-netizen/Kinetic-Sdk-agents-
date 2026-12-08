"""Backward-compatible alias for the Workspace Engine file-lock registry.

The implementation moved to :mod:`kinetic_sdk.workspace.filelock` (file
protection is a workspace concern, not a sub-agent concern). This module is
kept so existing ``kinetic_sdk.subagent.filelock`` imports keep working; new
code should import from ``kinetic_sdk.workspace``.
"""

from kinetic_sdk.workspace import (
    DEFAULT_LOCK_LEASE_SECONDS,
    FileLock,
    FileLockError,
    FileLockInfo,
    FileLockOwnershipError,
    FileLockRegistry,
    FileLockTimeoutError,
)

__all__ = [
    "DEFAULT_LOCK_LEASE_SECONDS",
    "FileLock",
    "FileLockInfo",
    "FileLockRegistry",
    "FileLockError",
    "FileLockOwnershipError",
    "FileLockTimeoutError",
]

