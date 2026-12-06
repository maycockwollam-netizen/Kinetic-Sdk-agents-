"""Textual-based terminal UI for the Kinetic CLI.

This package is a *pure interface layer*. It talks to the SDK only through
public interfaces and the :class:`~kinetic_sdk.event.bus.EventBus` — it never
imports internal Agent/Tool/Provider or Tool-Loop implementation details.

The TUI is an opt-in nicety: ``kinetic chat`` launches it when ``textual`` is
installed and falls back to the plain prompt otherwise (see
:mod:`kinetic_sdk.cli.main`).
"""

from kinetic_sdk.cli.tui.app import KineticTuiApp
from kinetic_sdk.cli.tui.screens import ChatScreen, SplashScreen

SPLASH_NAME = "kinetic"

__all__ = ["ChatScreen", "KineticTuiApp", "SplashScreen", "SPLASH_NAME"]