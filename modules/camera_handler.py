"""Camera handler for webcam operations."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from config import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH


LOGGER = logging.getLogger(__name__)


class CameraHandler:
    """Handle webcam initialization, frame reads, and cleanup."""

    def __init__(self, camera_index: int = CAMERA_INDEX) -> None:
        self.camera_index = camera_index
        self.capture: Optional[cv2.VideoCapture] = None
        try:
            self.capture = cv2.VideoCapture(self.camera_index)
            if not self.capture.isOpened():
                raise RuntimeError(
                    f"Camera not found or unavailable at index {self.camera_index}."
                )
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            LOGGER.info("Camera initialized at index %s.", self.camera_index)
        except Exception as exc:
            LOGGER.exception("Failed to initialize camera: %s", exc)
            raise

    def read_frame(self) -> Optional[np.ndarray]:
        """Read and return the current frame from webcam."""
        try:
            if self.capture is None or not self.capture.isOpened():
                LOGGER.error("Cannot read frame: camera is not initialized.")
                return None
            ok, frame = self.capture.read()
            if not ok:
                LOGGER.warning("Camera frame read failed.")
                return None
            return frame
        except Exception as exc:
            LOGGER.exception("Unexpected camera read error: %s", exc)
            return None

    def check_lighting(self, frame: np.ndarray) -> bool:
        """Return True when mean brightness is adequate (> 50)."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            is_ok = brightness > 50.0
            if not is_ok:
                LOGGER.warning("Insufficient lighting detected (brightness=%.2f).", brightness)
            return is_ok
        except Exception as exc:
            LOGGER.exception("Lighting check failed: %s", exc)
            return False

    def release(self) -> None:
        """Release webcam resources safely."""
        try:
            if self.capture is not None:
                self.capture.release()
                LOGGER.info("Camera released.")
        except Exception as exc:
            LOGGER.exception("Failed to release camera: %s", exc)
