"""
core/hand_tracker.py
=====================
Wraps the CURRENT MediaPipe Tasks API (`mediapipe.tasks.python.vision`) for
hand landmark detection. This intentionally avoids the legacy
`mediapipe.solutions.hands` API.

Reference: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        HandLandmarker,
        HandLandmarkerOptions,
        RunningMode,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mediapipe is required. Install it with: pip install mediapipe"
    ) from exc

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the hand_landmarker.task model file is missing."""


@dataclass
class DetectedHand:
    """A single detected hand, in normalized [0, 1] image coordinates."""

    landmarks: List[tuple] = field(default_factory=list)  # (x, y, z) * 21
    handedness: str = "Unknown"
    score: float = 0.0


class HandTracker:
    """
    Real-time single/multi-hand landmark detector built on the MediaPipe
    Tasks HandLandmarker (VIDEO running mode, CPU delegate by default).
    """

    def __init__(
        self,
        model_path: Path,
        num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise ModelNotFoundError(
                "Hand Landmarker model not found.\n"
                f"Expected file at: {model_path}\n"
                "See README.md 'Model setup' section for download instructions."
            )

        base_options = BaseOptions(model_asset_path=str(model_path))
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._start_time = time.time()
        logger.info("HandLandmarker initialized (num_hands=%d).", num_hands)

    def process(self, frame_rgb: np.ndarray) -> List[DetectedHand]:
        """
        Run detection on a single RGB frame (uint8, HxWx3) and return a list
        of DetectedHand instances (one per detected hand).
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = int((time.time() - self._start_time) * 1000)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands: List[DetectedHand] = []
        if not result.hand_landmarks:
            return hands

        for i, hand_landmarks in enumerate(result.hand_landmarks):
            label = "Unknown"
            score = 0.0
            if result.handedness and len(result.handedness) > i and result.handedness[i]:
                category = result.handedness[i][0]
                label = category.category_name
                score = category.score
            points = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]
            hands.append(DetectedHand(landmarks=points, handedness=label, score=score))

        return hands

    def select_primary_hand(self, hands: List[DetectedHand]) -> Optional[DetectedHand]:
        """
        The app supports one active hand. When multiple hands are detected,
        pick the one with the largest bounding box (closest to camera),
        breaking ties by detection confidence.
        """
        if not hands:
            return None
        if len(hands) == 1:
            return hands[0]

        from utils.geometry import bounding_box_area

        return max(hands, key=lambda h: (bounding_box_area(h.landmarks), h.score))

    def close(self) -> None:
        self._landmarker.close()
        logger.info("HandLandmarker closed.")
