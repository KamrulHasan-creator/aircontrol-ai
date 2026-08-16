"""
core/keyboard_controller.py
============================
Keyboard and media-key shortcuts, isolated from gesture-detection code.
All calls are single, discrete key presses — never held/repeated — so a
gesture can never spam a shortcut.
"""

from __future__ import annotations

import logging

import pyautogui

logger = logging.getLogger(__name__)


class KeyboardController:
    def __init__(self):
        pyautogui.PAUSE = 0

    def volume_up(self) -> None:
        pyautogui.press("volumeup", _pause=False)

    def volume_down(self) -> None:
        pyautogui.press("volumedown", _pause=False)

    def alt_tab(self) -> None:
        pyautogui.hotkey("alt", "tab", _pause=False)

    def win_d(self) -> None:
        pyautogui.hotkey("win", "d", _pause=False)
