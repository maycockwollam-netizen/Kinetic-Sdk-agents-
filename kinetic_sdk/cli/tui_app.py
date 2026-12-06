"""Compatibility shim for the Textual TUI.

The full implementation lives in :mod:`kinetic_sdk.cli.tui`. This module
keeps the historical import path (``from kinetic_sdk.cli.tui_app import
KineticTuiApp``) working.
"""

from kinetic_sdk.cli.tui.app import KineticTuiApp
from kinetic_sdk.cli.tui.screens import ChatScreen, SplashScreen

SPLASH_NAME = "kinetic"

__all__ = ["ChatScreen", "KineticTuiApp", "SplashScreen", "SPLASH_NAME"]
