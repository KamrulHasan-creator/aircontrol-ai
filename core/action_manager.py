"""
core/action_manager.py
=======================
The ONLY place in the app that decides whether a gesture-triggered action
actually runs (real control) or is just logged (TEST_MODE). Detection code
never calls PyAutoGUI directly — it calls ActionManager.execute(...).
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from core.keyboard_controller import KeyboardController
from core.mouse_controller import MouseController

logger = logging.getLogger(__name__)


class ActionManager:
    def __init__(
        self,
        mouse: MouseController,
        keyboard: KeyboardController,
        test_mode: bool = False,
    ):
        self.mouse = mouse
        self.keyboard = keyboard
        self.test_mode = test_mode
        self.last_action_label: str = "None"

    def execute(self, action: str, **kwargs) -> None:
        """Dispatch a named action. Extra kwargs are passed to the handler
        (e.g. norm_x/norm_y for move_cursor, delta for scroll)."""
        handler = getattr(self, f"_do_{action}", None)
        if handler is None:
            logger.warning("Unknown action requested: %s", action)
            return

        if self.test_mode:
            logger.info("[TEST MODE] Would execute: %s (%s)", action, kwargs)
            self.last_action_label = f"(test) {action}"
            return

        handler(**kwargs)
        self.last_action_label = action

    # ------------------------------------------------------------
    # Mouse actions
    # ------------------------------------------------------------
    def _do_move_cursor(self, norm_x: float, norm_y: float, **_) -> None:
        self.mouse.move_to(norm_x, norm_y)

    def _do_left_click(self, **_) -> None:
        self.mouse.left_click()

    def _do_right_click(self, **_) -> None:
        self.mouse.right_click()

    def _do_double_click(self, **_) -> None:
        self.mouse.double_click()

    def _do_drag_start(self, norm_x: Optional[float] = None, norm_y: Optional[float] = None, **_) -> None:
        if norm_x is not None and norm_y is not None:
            self.mouse.move_to(norm_x, norm_y)
        self.mouse.drag_start()

    def _do_drag(self, norm_x: float, norm_y: float, **_) -> None:
        self.mouse.move_to(norm_x, norm_y)

    def _do_drag_end(self, **_) -> None:
        self.mouse.drag_end()

    def _do_scroll(self, delta: float, sensitivity: float = 4.0, **_) -> None:
        self.mouse.scroll(delta, sensitivity=sensitivity)

    def _do_scroll_end(self, **_) -> None:
        pass  # nothing to release for scrolling

    # ------------------------------------------------------------
    # Keyboard / media actions
    # ------------------------------------------------------------
    def _do_volume_up(self, **_) -> None:
        self.keyboard.volume_up()

    def _do_volume_down(self, **_) -> None:
        self.keyboard.volume_down()

    def _do_alt_tab(self, **_) -> None:
        self.keyboard.alt_tab()

    def _do_win_d(self, **_) -> None:
        self.keyboard.win_d()

    # ------------------------------------------------------------
    # Safety
    # ------------------------------------------------------------
    def _do_pause(self, **_) -> None:
        """No-op: pausing is handled by the main loop (it stops calling
        execute() at all while paused). This entry exists so 'pause' can
        still be logged/tested like any other action."""
        pass
