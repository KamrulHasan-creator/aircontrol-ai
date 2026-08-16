"""
core/gesture_detector.py
=========================
Turns 21 hand landmarks into a single "raw" gesture label for the current
frame. This module is deliberately stateless / per-frame — temporal
stabilization, debouncing and cooldowns live in `gesture_state.py`.

Landmark indices follow the standard MediaPipe hand model:

    0  WRIST
    1  THUMB_CMC        2  THUMB_MCP        3  THUMB_IP        4  THUMB_TIP
    5  INDEX_MCP        6  INDEX_PIP        7  INDEX_DIP       8  INDEX_TIP
    9  MIDDLE_MCP       10 MIDDLE_PIP       11 MIDDLE_DIP      12 MIDDLE_TIP
    13 RING_MCP         14 RING_PIP         15 RING_DIP        16 RING_TIP
    17 PINKY_MCP        18 PINKY_PIP        19 PINKY_DIP       20 PINKY_TIP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from utils.geometry import calculate_distance

# --------------------------------------------------------------------------
# Landmark index constants
# --------------------------------------------------------------------------
WRIST = 0

THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_JOINTS = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

Point = Tuple[float, float, float]
Landmarks = List[Point]


# --------------------------------------------------------------------------
# Finger extension tests
# --------------------------------------------------------------------------
def _is_finger_extended(
    landmarks: Landmarks, finger: str, margin: float = 1.10, thumb_margin: float = 1.30
) -> bool:
    """
    A finger is treated as "extended" when its tip is meaningfully farther
    from the wrist than its PIP/MCP joints. This distance-based approach is
    robust to hand rotation (unlike a plain tip.y < pip.y comparison, which
    only works when the hand is held upright).

    The thumb is handled separately: it moves mostly sideways rather than
    "up", so its extension is measured against the index MCP instead of the
    wrist.
    """
    mcp_idx, pip_idx, _dip_idx, tip_idx = FINGER_JOINTS[finger]
    wrist = landmarks[WRIST]

    if finger == "thumb":
        index_mcp = landmarks[INDEX_MCP]
        tip = landmarks[tip_idx]
        mcp = landmarks[mcp_idx]
        dist_tip_to_index_mcp = calculate_distance(tip, index_mcp)
        dist_mcp_to_index_mcp = calculate_distance(mcp, index_mcp)
        return dist_tip_to_index_mcp > dist_mcp_to_index_mcp * thumb_margin

    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]
    mcp = landmarks[mcp_idx]
    dist_tip = calculate_distance(wrist, tip)
    dist_pip = calculate_distance(wrist, pip)
    dist_mcp = calculate_distance(wrist, mcp)
    return dist_tip > dist_pip and dist_tip > dist_mcp * margin


def is_index_extended(landmarks: Landmarks, **kw) -> bool:
    return _is_finger_extended(landmarks, "index", **kw)


def is_middle_extended(landmarks: Landmarks, **kw) -> bool:
    return _is_finger_extended(landmarks, "middle", **kw)


def is_ring_extended(landmarks: Landmarks, **kw) -> bool:
    return _is_finger_extended(landmarks, "ring", **kw)


def is_pinky_extended(landmarks: Landmarks, **kw) -> bool:
    return _is_finger_extended(landmarks, "pinky", **kw)


def is_thumb_extended(landmarks: Landmarks, **kw) -> bool:
    return _is_finger_extended(landmarks, "thumb", **kw)


def detect_fingers(
    landmarks: Landmarks, margin: float = 1.10, thumb_margin: float = 1.30
) -> Dict[str, bool]:
    """Return {'thumb': bool, 'index': bool, 'middle': bool, 'ring': bool, 'pinky': bool}."""
    return {
        "thumb": is_thumb_extended(landmarks, margin=margin, thumb_margin=thumb_margin),
        "index": is_index_extended(landmarks, margin=margin, thumb_margin=thumb_margin),
        "middle": is_middle_extended(landmarks, margin=margin, thumb_margin=thumb_margin),
        "ring": is_ring_extended(landmarks, margin=margin, thumb_margin=thumb_margin),
        "pinky": is_pinky_extended(landmarks, margin=margin, thumb_margin=thumb_margin),
    }


# --------------------------------------------------------------------------
# Pinch helpers
# --------------------------------------------------------------------------
def pinch_distance(landmarks: Landmarks, tip_a: int, tip_b: int) -> float:
    return calculate_distance(landmarks[tip_a], landmarks[tip_b])


def is_pinching(landmarks: Landmarks, tip_a: int, tip_b: int, threshold: float) -> bool:
    return pinch_distance(landmarks, tip_a, tip_b) < threshold


# --------------------------------------------------------------------------
# Raw gesture classification
# --------------------------------------------------------------------------
@dataclass
class RawGesture:
    name: str
    confidence: float
    fingertip: Point  # reference point (usually index tip) for cursor/scroll math
    center: Point      # centroid used for movement-delta tracking


# Gesture priority (highest first). Determines which check runs first when
# a hand pose could match more than one pattern (see README "Gesture priority").
PRIORITY_ORDER = [
    "PAUSE_OPEN_HAND",
    "PAUSE_FIST",
    "PINCH_INDEX",       # covers both click and drag; resolved temporally in gesture_state
    "PINCH_MIDDLE",
    "TWO_FINGER",         # covers both double-click and scroll; resolved temporally
    "THUMB_UP",
    "THUMB_DOWN",
    "FOUR_FINGERS",
    "THREE_FINGERS",
    "MOVE_CURSOR",
]


def classify_frame(
    landmarks: Landmarks,
    pinch_threshold: float,
    finger_margin: float = 1.10,
    thumb_margin: float = 1.30,
) -> RawGesture:
    """
    Classify a single frame's landmarks into one raw gesture label,
    respecting the fixed priority order so ambiguous poses resolve
    predictably (e.g. a pinch always wins over "move cursor").
    """
    fingers = detect_fingers(landmarks, margin=finger_margin, thumb_margin=thumb_margin)
    index_tip = landmarks[INDEX_TIP]
    middle_tip = landmarks[MIDDLE_TIP]
    thumb_tip = landmarks[THUMB_TIP]
    wrist = landmarks[WRIST]

    all_extended = all(fingers.values())
    all_closed = not any(fingers.values())

    # 1-2: Safety / pause gestures have absolute priority.
    if all_extended:
        return RawGesture("PAUSE_OPEN_HAND", 1.0, index_tip, wrist)
    if all_closed:
        return RawGesture("PAUSE_FIST", 1.0, index_tip, wrist)

    # 3-4: Pinches (index+thumb -> click/drag, middle+thumb -> right click).
    # Index-thumb is checked first per priority (drag also needs it).
    if is_pinching(landmarks, THUMB_TIP, INDEX_TIP, pinch_threshold):
        dist = pinch_distance(landmarks, THUMB_TIP, INDEX_TIP)
        conf = max(0.0, 1.0 - dist / pinch_threshold)
        return RawGesture("PINCH_INDEX", conf, index_tip, index_tip)

    if is_pinching(landmarks, THUMB_TIP, MIDDLE_TIP, pinch_threshold):
        dist = pinch_distance(landmarks, THUMB_TIP, MIDDLE_TIP)
        conf = max(0.0, 1.0 - dist / pinch_threshold)
        return RawGesture("PINCH_MIDDLE", conf, index_tip, middle_tip)

    # 5: Two-finger pose (index + middle extended, ring & pinky closed) is
    # shared by double-click (still) and scroll (moving) — see gesture_state.
    if fingers["index"] and fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        center = ((index_tip[0] + middle_tip[0]) / 2, (index_tip[1] + middle_tip[1]) / 2, 0.0)
        return RawGesture("TWO_FINGER", 0.9, index_tip, center)

    # 6: Thumb up / down (only thumb extended).
    if fingers["thumb"] and not any(v for k, v in fingers.items() if k != "thumb"):
        if thumb_tip[1] < wrist[1] - 0.05:
            return RawGesture("THUMB_UP", 0.9, thumb_tip, thumb_tip)
        if thumb_tip[1] > wrist[1] + 0.05:
            return RawGesture("THUMB_DOWN", 0.9, thumb_tip, thumb_tip)

    # 7: Four fingers (index, middle, ring, pinky extended; thumb closed) -> WIN+D
    if (
        fingers["index"]
        and fingers["middle"]
        and fingers["ring"]
        and fingers["pinky"]
        and not fingers["thumb"]
    ):
        return RawGesture("FOUR_FINGERS", 0.85, index_tip, index_tip)

    # 8: Three fingers (index, middle, ring extended) -> ALT+TAB
    if (
        fingers["index"]
        and fingers["middle"]
        and fingers["ring"]
        and not fingers["pinky"]
        and not fingers["thumb"]
    ):
        return RawGesture("THREE_FINGERS", 0.85, index_tip, index_tip)

    # 9: Default cursor movement — index only.
    if fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return RawGesture("MOVE_CURSOR", 0.9, index_tip, index_tip)

    return RawGesture("UNKNOWN", 0.0, index_tip, index_tip)
