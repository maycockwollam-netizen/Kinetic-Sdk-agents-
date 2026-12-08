"""Backward-compatibility for the Docker Engine extraction (Phase 4 cleanup).

The container argv builders moved from ``kinetic_sdk.terminal.docker`` to the
new Docker Engine package ``kinetic_sdk.docker``. The old path must keep
working as a re-export shim, resolving to the exact same objects.
"""

from __future__ import annotations

from kinetic_sdk import docker as docker_engine
from kinetic_sdk.docker import (
    SandboxWrapperError,
    docker_exec_wrapper,
    docker_run_wrapper,
)
from kinetic_sdk.terminal import docker as terminal_docker_shim


def test_terminal_docker_shim_resolves_to_same_objects():
    assert terminal_docker_shim.docker_exec_wrapper is docker_exec_wrapper
    assert terminal_docker_shim.docker_run_wrapper is docker_run_wrapper
    assert terminal_docker_shim.SandboxWrapperError is SandboxWrapperError


def test_docker_engine_exports_wrappers():
    assert docker_engine.docker_exec_wrapper is docker_exec_wrapper
    assert docker_engine.docker_run_wrapper is docker_run_wrapper
    assert docker_engine.SandboxWrapperError is SandboxWrapperError


def test_shim_builds_same_argv():
    assert terminal_docker_shim.docker_run_wrapper("alpine", network=None) == docker_engine.docker_run_wrapper(
        "alpine", network=None
    )