"""Textual-based terminal UI for the Kinetic CLI.

This package is a *pure interface layer*. It talks to the SDK only through
public interfaces and the :class:`~kinetic_sdk.event.bus.EventBus` — it never
imports internal Agent/Tool/Provider or Tool-Loop implementation details.

``textual`` is optional, so the package must stay importable without it:
``kinetic chat`` only instantiates the TUI when ``textual`` is installed and
falls back to the plain prompt otherwise (see :mod:`kinetic_sdk.cli.main`).
The convenience re-exports below are therefore lazy — importing a submodule
such as :mod:`kinetic_sdk.cli.tui.provider` (which has no Textual dependency)
must not force ``import textual`` via :mod:`kinetic_sdk.cli.tui.app`.
"""

from __future__ import annotations

from typing import Any

SPLASH_NAME = "kinetic"

__all__ = ["ChatScreen", "KineticTuiApp", "SplashScreen", "SPLASH_NAME"]


def __getattr__(name: str) -> Any:
    """Lazy re-exports so the package imports without ``textual`` installed."""
    if name == "KineticTuiApp":
        from kinetic_sdk.cli.tui.app import KineticTuiApp

        return KineticTuiApp
    if name in ("ChatScreen", "SplashScreen"):
        from kinetic_sdk.cli.tui.screens import ChatScreen, SplashScreen

        return {"ChatScreen": ChatScreen, "SplashScreen": SplashScreen}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")