"""
config.py
=========
Central, easy-to-edit configuration for AirControl AI.

Every "magic number" used across the application lives here so the whole
system can be tuned without touching detection / control logic.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "assets" / "hand_landmarker.task"
LOG_DIR = BASE_DIR / "logs"

# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
CAMERA_INDEX = 0                # try this first
CAMERA_FALLBACK_INDEX = 1       # tried automatically if CAMERA_INDEX fails
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30
MIRROR_PREVIEW = True           # flip preview horizontally (natural "mirror" feel)

# --------------------------------------------------------------------------
# MediaPipe Hand Landmarker
# --------------------------------------------------------------------------
NUM_HANDS = 1
HAND_DETECTION_CONFIDENCE = 0.6
HAND_PRESENCE_CONFIDENCE = 0.6
HAND_TRACKING_CONFIDENCE = 0.6

# --------------------------------------------------------------------------
# Geometry / gesture thresholds
# --------------------------------------------------------------------------
# Pinch is measured as normalized (0..1) distance between two landmarks.
PINCH_THRESHOLD = 0.06          # distance below which fingers are "touching"
PINCH_RELEASE_THRESHOLD = 0.09  # hysteresis: must open beyond this to "release"

# A finger is considered "extended" using a distance-from-wrist heuristic
# (see utils/geometry.py + core/gesture_detector.py). These multipliers add
# a small margin so borderline poses don't flicker between states.
FINGER_EXTEND_MARGIN = 1.10
THUMB_EXTEND_MARGIN = 1.30

# --------------------------------------------------------------------------
# Temporal stabilization / debouncing
# --------------------------------------------------------------------------
GESTURE_STABLE_FRAMES = 6       # consecutive identical frames to "confirm" a gesture
ACTION_COOLDOWN = 0.35          # seconds between repeated one-shot actions
PINCH_HOLD_FOR_DRAG = 0.30      # seconds a pinch must be held before it becomes a drag
DOUBLE_CLICK_HOLD_FRAMES = 8    # frames the two-finger pose must stay still
MOVEMENT_STILL_THRESHOLD = 0.015  # normalized movement considered "not moving"

# --------------------------------------------------------------------------
# Mouse movement
# --------------------------------------------------------------------------
SMOOTHING_FACTOR = 0.35         # exponential smoothing alpha (0=no smoothing, 1=frozen)
MOUSE_SENSITIVITY = 1.0         # multiplier applied after screen mapping
DEAD_ZONE = 0.01                # normalized dead-zone radius to suppress jitter

# Active tracking region within the camera frame (normalized 0..1).
# Keeping the hand near the frame edges maps to the screen edges without
# requiring the user to reach the very edge of the webcam view.
ACTIVE_REGION_X = (0.10, 0.90)
ACTIVE_REGION_Y = (0.10, 0.90)

# --------------------------------------------------------------------------
# Scroll
# --------------------------------------------------------------------------
SCROLL_SENSITIVITY = 4          # multiplier applied to vertical delta
SCROLL_MOVE_THRESHOLD = 0.02    # normalized vertical movement required to scroll

# --------------------------------------------------------------------------
# Safety
# --------------------------------------------------------------------------
EMERGENCY_STOP_KEY = "esc"      # instantly exits the application
PAUSE_TOGGLE_KEY = "p"          # toggles gesture control on/off
PYAUTOGUI_FAILSAFE = True       # keep PyAutoGUI's corner fail-safe enabled
MIN_HAND_PRESENCE_TO_ACT = 0.5  # below this confidence, no actions are executed

# --------------------------------------------------------------------------
# Gesture -> action mapping
# --------------------------------------------------------------------------
# This is the single source of truth connecting a recognized gesture name
# to an ActionManager method name. Edit this dictionary to remap gestures
# without touching detection code.
GESTURE_ACTIONS = {
    "MOVE_CURSOR": "move_cursor",
    "PINCH_INDEX_CLICK": "left_click",
    "PINCH_INDEX_DRAG": "drag",
    "PINCH_MIDDLE": "right_click",
    "TWO_FINGER_DOUBLE_CLICK": "double_click",
    "TWO_FINGER_SCROLL": "scroll",
    "OPEN_HAND": "pause",
    "FIST": "pause",
    "THUMB_UP": "volume_up",
    "THUMB_DOWN": "volume_down",
    "THREE_FINGERS": "alt_tab",
    "FOUR_FINGERS": "win_d",
}

# --------------------------------------------------------------------------
# Test mode
# --------------------------------------------------------------------------
# When True, no real mouse/keyboard actions are executed. The action that
# *would* have run is only logged and shown on screen. Use this to safely
# tune gestures before enabling real control.
TEST_MODE = False

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_TO_FILE = True
