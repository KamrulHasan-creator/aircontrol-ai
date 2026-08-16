"""
core/mouse_controller.py
=========================
Everything related to translating a normalized fingertip position into
smooth, safe on-screen mouse behavior. All PyAutoGUI calls for the mouse
live here — gesture/detector code never touches PyAutoGUI directly.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import pyautogui

from utils.geometry import clamp, map_range
from utils.smoothing import ExponentialSmoother2D

logger = logging.getLogger(__name__)


class MouseController:
    def __init__(
        self,
        smoothing_factor: float = 0.35,
        sensitivity: float = 1.0,
        dead_zone: float = 0.01,
        active_region_x: Tuple[float, float] = (0.10, 0.90),
        active_region_y: Tuple[float, float] = (0.10, 0.90),
        failsafe: bool = True,
    ):
        pyautogui.FAILSAFE = failsafe
        pyautogui.PAUSE = 0  # we manage our own timing/cooldowns

        self.screen_w, self.screen_h = pyautogui.size()
        self.smoother = ExponentialSmoother2D(alpha=smoothing_factor)
        self.sensitivity = sensitivity
        self.dead_zone = dead_zone
        self.active_region_x = active_region_x
        self.active_region_y = active_region_y

        self._is_dragging = False
        self._last_raw: Optional[Tuple[float, float]] = None

        logger.info("MouseController initialized. Screen size: %dx%d", self.screen_w, self.screen_h)

    # ------------------------------------------------------------
    def _map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        x0, x1 = self.active_region_x
        y0, y1 = self.active_region_y
        screen_x = map_range(norm_x, x0, x1, 0, self.screen_w)
        screen_y = map_range(norm_y, y0, y1, 0, self.screen_h)
        return screen_x, screen_y

    def _apply_dead_zone(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        if self._last_raw is None:
            self._last_raw = (norm_x, norm_y)
            return norm_x, norm_y
        last_x, last_y = self._last_raw
        if abs(norm_x - last_x) < self.dead_zone and abs(norm_y - last_y) < self.dead_zone:
            return last_x, last_y
        self._last_raw = (norm_x, norm_y)
        return norm_x, norm_y

    # ------------------------------------------------------------
    def move_to(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Move the cursor toward a normalized fingertip position, with
        dead-zone filtering + exponential smoothing to avoid jitter."""
        norm_x, norm_y = self._apply_dead_zone(norm_x, norm_y)
        screen_x, screen_y = self._map_to_screen(norm_x, norm_y)

        screen_x *= self.sensitivity
        screen_y *= self.sensitivity

        smooth_x, smooth_y = self.smoother.update(screen_x, screen_y)
        smooth_x = int(clamp(smooth_x, 0, self.screen_w - 1))
        smooth_y = int(clamp(smooth_y, 0, self.screen_h - 1))

        pyautogui.moveTo(smooth_x, smooth_y, _pause=False)
        return smooth_x, smooth_y

    def reset_smoothing(self) -> None:
        """Call when the hand is lost or control resumes, to avoid a big
        jump when tracking picks back up."""
        self.smoother.reset()
        self._last_raw = None

    # ------------------------------------------------------------
    def left_click(self) -> None:
        pyautogui.click(button="left", _pause=False)

    def right_click(self) -> None:
        pyautogui.click(button="right", _pause=False)

    def double_click(self) -> None:
        pyautogui.doubleClick(_pause=False)

    def drag_start(self) -> None:
        if not self._is_dragging:
            pyautogui.mouseDown(button="left", _pause=False)
            self._is_dragging = True
            logger.info("Drag started.")

    def drag_end(self) -> None:
        if self._is_dragging:
            pyautogui.mouseUp(button="left", _pause=False)
            self._is_dragging = False
            logger.info("Drag ended.")

    @property
    def is_dragging(self) -> bool:
        return self._is_dragging

    def scroll(self, delta: float, sensitivity: float = 4.0) -> None:
        """`delta` is a normalized vertical movement (positive = hand moved
        down). We invert it so moving the hand up scrolls up, matching
        natural expectations."""
        amount = int(-delta * sensitivity * 100)
        if amount != 0:
            pyautogui.scroll(amount, _pause=False)
