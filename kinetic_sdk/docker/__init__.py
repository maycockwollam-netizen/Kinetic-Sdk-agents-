"""Docker Engine: container runtime integration for the SDK.

Owns the container argv builders used to isolate tool execution
(``TerminalTool`` via :mod:`kinetic_sdk.terminal`) and container-backed
workspaces (:mod:`kinetic_sdk.workspace`). Runtime-specific helpers live in
:mod:`kinetic_sdk.docker.wrappers`; this package is the public surface.

This package is deliberately independent of both the Workspace and Terminal
engines so neither needs to reach into the other's internals.
"""

from kinetic_sdk.docker.wrappers import (
    SandboxWrapperError,
    docker_exec_wrapper,
    docker_run_wrapper,
)

__all__ = ["SandboxWrapperError", "docker_exec_wrapper", "docker_run_wrapper"]