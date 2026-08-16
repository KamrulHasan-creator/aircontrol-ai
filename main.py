"""
main.py
=======
AirControl AI — real-time webcam hand-gesture control for Windows laptops.

Run:
    python main.py

Controls while running:
    ESC  - emergency stop (quits immediately)
    P    - toggle pause / resume gesture control
    (or use the Tkinter control panel's START / PAUSE / STOP buttons)
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2

import config
from core.action_manager import ActionManager
from core.camera import Camera, CameraError
from core.gesture_detector import classify_frame
from core.gesture_state import GestureStateMachine
from core.hand_tracker import HandTracker, ModelNotFoundError
from core.keyboard_controller import KeyboardController
from core.mouse_controller import MouseController
from ui.control_panel import ControlPanel, SharedState


def setup_logging() -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if config.LOG_TO_FILE:
        config.LOG_DIR.mkdir(exist_ok=True)
        handlers.append(logging.FileHandler(config.LOG_DIR / "aircontrol.log", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


logger = logging.getLogger("aircontrol")

# Landmark indices reused for drawing.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]


def draw_landmarks(frame, landmarks, w, h) -> None:
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 120, 255), -1)


def draw_overlay(frame, *, gesture: str, action: str, fps: float, control_state: str,
                  confidence: float, hand_present: bool) -> None:
    h, w = frame.shape[:2]
    overlay_lines = [
        f"Gesture: {gesture}",
        f"Confidence: {confidence:.2f}",
        f"Action: {action}",
        f"Control: {control_state}",
        f"FPS: {fps:.1f}",
        f"Hand: {'YES' if hand_present else 'NO'}",
    ]
    y = 24
    for line in overlay_lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22

    cv2.putText(
        frame, "ESC: quit   P: pause/resume", (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
    )


def main() -> int:
    setup_logging()
    logger.info("Starting AirControl AI...")

    shared_state = SharedState()
    shared_state.camera_index = config.CAMERA_INDEX
    shared_state.mouse_sensitivity = config.MOUSE_SENSITIVITY
    shared_state.scroll_sensitivity = config.SCROLL_SENSITIVITY
    shared_state.pinch_threshold = config.PINCH_THRESHOLD
    shared_state.gesture_confidence = config.HAND_DETECTION_CONFIDENCE
    shared_state.smoothing_factor = config.SMOOTHING_FACTOR
    shared_state.action_cooldown = config.ACTION_COOLDOWN

    panel = ControlPanel(shared_state)
    panel.start()

    try:
        tracker = HandTracker(
            model_path=config.MODEL_PATH,
            num_hands=config.NUM_HANDS,
            min_detection_confidence=config.HAND_DETECTION_CONFIDENCE,
            min_presence_confidence=config.HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.HAND_TRACKING_CONFIDENCE,
        )
    except ModelNotFoundError as exc:
        logger.error(str(exc))
        print(f"\nERROR: {exc}\n")
        shared_state.request_stop()
        return 1

    try:
        camera = Camera(
            primary_index=config.CAMERA_INDEX,
            fallback_index=config.CAMERA_FALLBACK_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
        )
        camera.start()
    except CameraError as exc:
        logger.error(str(exc))
        print(f"\nERROR: {exc}\n")
        shared_state.request_stop()
        tracker.close()
        return 1

    shared_state.update_status(camera_on=True)

    mouse = MouseController(
        smoothing_factor=config.SMOOTHING_FACTOR,
        sensitivity=config.MOUSE_SENSITIVITY,
        dead_zone=config.DEAD_ZONE,
        active_region_x=config.ACTIVE_REGION_X,
        active_region_y=config.ACTIVE_REGION_Y,
        failsafe=config.PYAUTOGUI_FAILSAFE,
    )
    keyboard = KeyboardController()
    action_manager = ActionManager(mouse, keyboard, test_mode=config.TEST_MODE)

    state_machine = GestureStateMachine(
        stable_frames=config.GESTURE_STABLE_FRAMES,
        action_cooldown=config.ACTION_COOLDOWN,
        pinch_hold_for_drag=config.PINCH_HOLD_FOR_DRAG,
        double_click_hold_frames=config.DOUBLE_CLICK_HOLD_FRAMES,
        movement_still_threshold=config.MOVEMENT_STILL_THRESHOLD,
        scroll_move_threshold=config.SCROLL_MOVE_THRESHOLD,
    )

    window_name = "AirControl AI - Preview (ESC to quit)"
    cv2.namedWindow(window_name)

    frame_times = []
    was_hand_present = False

    try:
        while True:
            snap = shared_state.snapshot()
            if snap["stop_requested"]:
                break

            ok, frame = camera.read()
            if not ok:
                logger.warning("Failed to read frame from camera.")
                continue

            if config.MIRROR_PREVIEW:
                frame = cv2.flip(frame, 1)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]

            hands = tracker.process(frame_rgb)
            primary = tracker.select_primary_hand(hands)

            gesture_label = "NONE"
            action_label = "None"
            confidence = 0.0
            hand_present = primary is not None

            if hand_present and primary.score >= config.MIN_HAND_PRESENCE_TO_ACT:
                if not was_hand_present:
                    mouse.reset_smoothing()
                was_hand_present = True

                draw_landmarks(frame, primary.landmarks, w, h)

                raw = classify_frame(
                    primary.landmarks,
                    pinch_threshold=snap["pinch_threshold"],
                    finger_margin=config.FINGER_EXTEND_MARGIN,
                    thumb_margin=config.THUMB_EXTEND_MARGIN,
                )
                confidence = raw.confidence
                out = state_machine.update(raw)
                gesture_label = state_machine.last_stable_gesture

                paused = snap["paused"]

                if not paused:
                    for action in out.triggered:
                        kwargs = {}
                        if action in ("drag", "drag_start") and out.reference_point:
                            kwargs = {"norm_x": out.reference_point[0], "norm_y": out.reference_point[1]}
                        action_manager.execute(action, **kwargs)
                        action_label = action

                    if out.continuous == "MOVE_CURSOR" and out.reference_point:
                        action_manager.execute(
                            "move_cursor", norm_x=out.reference_point[0], norm_y=out.reference_point[1]
                        )
                        action_label = "move_cursor"
                    elif out.continuous == "PINCH_INDEX_DRAG" and out.reference_point:
                        action_manager.execute(
                            "drag", norm_x=out.reference_point[0], norm_y=out.reference_point[1]
                        )
                        action_label = "drag"
                    elif out.continuous == "TWO_FINGER_SCROLL":
                        action_manager.execute(
                            "scroll", delta=out.scroll_delta, sensitivity=snap["scroll_sensitivity"]
                        )
                        action_label = "scroll"
                    elif out.continuous == "PAUSE":
                        shared_state.set_paused(True)
                        action_label = "pause"
                else:
                    action_label = "(paused)"
            else:
                # Hand lost: stop any in-progress continuous action safely.
                if was_hand_present:
                    state_machine.reset()
                    if mouse.is_dragging:
                        action_manager.execute("drag_end")
                    mouse.reset_smoothing()
                was_hand_present = False

            # ---- FPS ----
            now = time.time()
            frame_times.append(now)
            frame_times = [t for t in frame_times if now - t <= 1.0]
            fps = float(len(frame_times))

            control_state = "PAUSED" if snap["paused"] else "ACTIVE"
            draw_overlay(
                frame,
                gesture=gesture_label,
                action=action_label,
                fps=fps,
                control_state=control_state,
                confidence=confidence,
                hand_present=hand_present,
            )

            shared_state.update_status(
                hand_detected=hand_present,
                gesture=gesture_label,
                action=action_label,
                fps=fps,
                control_state=control_state,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                logger.info("ESC pressed -> emergency stop.")
                break
            if key in (ord("p"), ord("P")):
                shared_state.toggle_paused()

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        logger.info("Shutting down...")
        if mouse.is_dragging:
            mouse.drag_end()
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
        shared_state.request_stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
