"""
core/camera.py
===============
Thin OpenCV VideoCapture wrapper that:
  * tries the configured camera index, then falls back to a second index
  * enforces a small, CPU-friendly resolution
  * exposes clean start/read/release lifecycle methods
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when no working webcam can be opened."""


class Camera:
    def __init__(
        self,
        primary_index: int = 0,
        fallback_index: int = 1,
        width: int = 640,
        height: int = 480,
    ):
        self.primary_index = primary_index
        self.fallback_index = fallback_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self.active_index: Optional[int] = None

    def start(self) -> None:
        for index in (self.primary_index, self.fallback_index):
            logger.info("Attempting to open camera index %d", index)
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if _is_windows() else cv2.VideoCapture(index)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                # Reduce internal buffering so we always get the latest frame.
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._cap = cap
                self.active_index = index
                logger.info("Camera %d opened successfully.", index)
                return
            if cap is not None:
                cap.release()
            logger.warning("Camera index %d failed to open.", index)

        raise CameraError(
            "Could not open any webcam (tried indices "
            f"{self.primary_index} and {self.fallback_index}). "
            "Check that the camera is connected and not in use by another app."
        )

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None:
            raise CameraError("Camera.start() must be called before read().")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            logger.info("Camera released.")
            self._cap = None

    def __enter__(self) -> "Camera":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def _is_windows() -> bool:
    import platform

    return platform.system().lower() == "windows"
