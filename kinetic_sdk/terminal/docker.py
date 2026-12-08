"""Backward-compatible alias for the Docker Engine runtime.

The container argv builders now live in :mod:`kinetic_sdk.docker` (the Docker
Engine). This module is kept as a compatibility shim so existing imports of
``kinetic_sdk.terminal.docker`` keep working; new code should import from
``kinetic_sdk.docker`` directly.
"""

from kinetic_sdk.docker import (
    SandboxWrapperError,
    docker_exec_wrapper,
    docker_run_wrapper,
)

__all__ = ["SandboxWrapperError", "docker_exec_wrapper", "docker_run_wrapper"]
