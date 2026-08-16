"""
core/gesture_state.py
======================
Converts the per-frame raw gesture stream from `gesture_detector.py` into
a small set of reliable, debounced events:

  * `continuous`   - a gesture that should keep driving an action every
                      frame it is active (MOVE_CURSOR, TWO_FINGER_SCROLL,
                      PINCH_INDEX_DRAG, PAUSE)
  * `triggered`     - a list of one-shot actions fired exactly once for a
                      discrete gesture occurrence (left_click, right_click,
                      double_click, alt_tab, win_d, volume_up, volume_down)

Design notes / conflict resolution (see project spec section 25):

  * PINCH_INDEX is ambiguous between "click" and "drag". We resolve this by
    timing: if released before PINCH_HOLD_FOR_DRAG seconds -> click. If
    held longer -> drag (mouse down, moves with the pinch, mouse up on
    release).
  * TWO_FINGER is ambiguous between "double-click" (held still) and
    "scroll" (moving vertically). We resolve this by watching the
    hand-center movement: if it stays within MOVEMENT_STILL_THRESHOLD for
    DOUBLE_CLICK_HOLD_FRAMES frames, we fire a double-click. If it moves
    beyond the scroll threshold, we switch into scroll mode instead and
    suppress the double-click for the remainder of that gesture instance.
  * Pause gestures (OPEN_HAND / FIST) always take priority and reset all
    other in-progress state machines to prevent stuck drags/clicks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from core.gesture_detector import RawGesture
from utils.smoothing import RollingHistory

logger = logging.getLogger(__name__)


@dataclass
class StateOutput:
    continuous: Optional[str] = None          # e.g. "MOVE_CURSOR", "TWO_FINGER_SCROLL", "PINCH_INDEX_DRAG", "PAUSE"
    triggered: List[str] = field(default_factory=list)  # e.g. ["left_click"]
    reference_point: Optional[Tuple[float, float, float]] = None
    scroll_delta: float = 0.0
    debug_label: str = "UNKNOWN"


class GestureStateMachine:
    def __init__(
        self,
        stable_frames: int = 6,
        action_cooldown: float = 0.35,
        pinch_hold_for_drag: float = 0.30,
        double_click_hold_frames: int = 8,
        movement_still_threshold: float = 0.015,
        scroll_move_threshold: float = 0.02,
    ):
        self.stable_frames = stable_frames
        self.action_cooldown = action_cooldown
        self.pinch_hold_for_drag = pinch_hold_for_drag
        self.double_click_hold_frames = double_click_hold_frames
        self.movement_still_threshold = movement_still_threshold
        self.scroll_move_threshold = scroll_move_threshold

        self._history = RollingHistory(maxlen=stable_frames)
        self._last_action_time = 0.0

        # Pinch (index) state: "idle" | "pending" | "dragging"
        self._pinch_state = "idle"
        self._pinch_start_time = 0.0

        # Pinch (middle / right-click) state
        self._right_pinch_active = False

        # Two-finger (double-click / scroll) state
        self._two_finger_mode = None  # None | "watching" | "scrolling" | "double_clicked"
        self._two_finger_center_history = RollingHistory(maxlen=6)
        self._two_finger_still_count = 0

        # Generic "already fired, wait for release" flags for simple triggers
        self._simple_fired = {
            "THUMB_UP": False,
            "THUMB_DOWN": False,
            "THREE_FINGERS": False,
            "FOUR_FINGERS": False,
            "PAUSE_OPEN_HAND": False,
            "PAUSE_FIST": False,
        }

        self.last_stable_gesture: str = "UNKNOWN"

    # ----------------------------------------------------------------
    def reset(self) -> None:
        """Force everything back to idle (used when the hand is lost or
        control is paused, to avoid stuck drags/clicks)."""
        if self._pinch_state == "dragging":
            logger.info("Gesture state reset while dragging -> releasing drag.")
        self._pinch_state = "idle"
        self._right_pinch_active = False
        self._two_finger_mode = None
        self._two_finger_still_count = 0
        self._two_finger_center_history.clear()
        self._history.clear()
        for k in self._simple_fired:
            self._simple_fired[k] = False

    # ----------------------------------------------------------------
    def _cooldown_ready(self) -> bool:
        return (time.time() - self._last_action_time) >= self.action_cooldown

    def _fire(self, action_gesture_name: str) -> None:
        self._last_action_time = time.time()
        logger.info("Gesture confirmed -> %s", action_gesture_name)

    # ----------------------------------------------------------------
    def update(self, raw: RawGesture) -> StateOutput:
        """Feed one frame's raw gesture in, get a resolved output back."""
        self._history.push(raw.name)
        stable = self._history.majority() if self._history.is_full() else None
        out = StateOutput(reference_point=raw.fingertip, debug_label=raw.name)

        # Pause gestures always win and clear other state machines.
        if raw.name in ("PAUSE_OPEN_HAND", "PAUSE_FIST"):
            if stable == raw.name:
                if self._pinch_state == "dragging":
                    out.triggered.append("drag_end")
                self.reset()
                out.continuous = "PAUSE"
                self.last_stable_gesture = raw.name
            return out

        # Any other gesture: if we were actively dragging and the pinch
        # broke, end the drag. (A "pending" pinch that releases early is
        # NOT a drag — it's handled just below as a click.)
        if raw.name != "PINCH_INDEX" and self._pinch_state == "dragging":
            out.triggered.append("drag_end")
            self._pinch_state = "idle"

        if raw.name != "PINCH_MIDDLE" and self._right_pinch_active:
            self._right_pinch_active = False

        if raw.name != "TWO_FINGER" and self._two_finger_mode is not None:
            if self._two_finger_mode == "scrolling":
                out.triggered.append("scroll_end")
            self._two_finger_mode = None
            self._two_finger_still_count = 0
            self._two_finger_center_history.clear()

        # ---------------- PINCH_INDEX: click vs drag ----------------
        if raw.name == "PINCH_INDEX":
            now = time.time()
            if self._pinch_state == "idle":
                self._pinch_state = "pending"
                self._pinch_start_time = now
            elif self._pinch_state == "pending":
                held = now - self._pinch_start_time
                if held >= self.pinch_hold_for_drag:
                    self._pinch_state = "dragging"
                    out.triggered.append("drag_start")
                    out.continuous = "PINCH_INDEX_DRAG"
                else:
                    out.continuous = "PINCH_INDEX_PENDING"  # not yet acted on
            elif self._pinch_state == "dragging":
                out.continuous = "PINCH_INDEX_DRAG"
            self.last_stable_gesture = "PINCH_INDEX"
            out.reference_point = raw.fingertip
            return out

        if self._pinch_state == "pending" and raw.name != "PINCH_INDEX":
            # Pinch released quickly -> a click.
            if self._cooldown_ready():
                out.triggered.append("left_click")
                self._fire("left_click")
            self._pinch_state = "idle"

        # ---------------- PINCH_MIDDLE: right click ----------------
        if raw.name == "PINCH_MIDDLE":
            if stable == "PINCH_MIDDLE" and not self._right_pinch_active and self._cooldown_ready():
                out.triggered.append("right_click")
                self._fire("right_click")
                self._right_pinch_active = True
            self.last_stable_gesture = "PINCH_MIDDLE"
            return out

        # ---------------- TWO_FINGER: double-click vs scroll ----------------
        if raw.name == "TWO_FINGER":
            self._two_finger_center_history.push(raw.center)
            if self._two_finger_mode is None:
                self._two_finger_mode = "watching"
                self._two_finger_still_count = 0

            movement = self._recent_vertical_movement()

            if self._two_finger_mode == "watching":
                if abs(movement) >= self.scroll_move_threshold:
                    self._two_finger_mode = "scrolling"
                else:
                    self._two_finger_still_count += 1
                    if self._two_finger_still_count >= self.double_click_hold_frames and self._cooldown_ready():
                        out.triggered.append("double_click")
                        self._fire("double_click")
                        self._two_finger_mode = "double_clicked"  # wait for release

            if self._two_finger_mode == "scrolling":
                out.continuous = "TWO_FINGER_SCROLL"
                out.scroll_delta = movement

            self.last_stable_gesture = "TWO_FINGER"
            out.reference_point = raw.center
            return out

        # ---------------- Simple one-shot gestures ----------------
        if raw.name in self._simple_fired:
            if stable == raw.name and not self._simple_fired[raw.name] and self._cooldown_ready():
                action = {
                    "THUMB_UP": "volume_up",
                    "THUMB_DOWN": "volume_down",
                    "THREE_FINGERS": "alt_tab",
                    "FOUR_FINGERS": "win_d",
                }[raw.name]
                out.triggered.append(action)
                self._fire(action)
                self._simple_fired[raw.name] = True
            self.last_stable_gesture = raw.name
            return out
        else:
            # Any other gesture releases pending "fired" flags so the next
            # occurrence of a one-shot gesture can fire again.
            for k in self._simple_fired:
                self._simple_fired[k] = False

        # ---------------- Continuous cursor movement ----------------
        if raw.name == "MOVE_CURSOR":
            out.continuous = "MOVE_CURSOR"
            self.last_stable_gesture = "MOVE_CURSOR"
            return out

        self.last_stable_gesture = "UNKNOWN"
        return out

    # ----------------------------------------------------------------
    def _recent_vertical_movement(self) -> float:
        """Normalized vertical delta between the oldest and newest tracked
        two-finger centers in the short history buffer."""
        points = list(self._two_finger_center_history)
        if len(points) < 2:
            return 0.0
        return points[-1][1] - points[0][1]  # positive = moved down
