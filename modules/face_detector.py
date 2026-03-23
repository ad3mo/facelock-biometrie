"""Face detection module using MediaPipe."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import MIN_FACE_CONFIDENCE


LOGGER = logging.getLogger(__name__)
BBox = Tuple[int, int, int, int]


class FaceDetector:
    """Detect faces and extract normalized face crops."""

    def __init__(self) -> None:
        try:
            self._mp_face_detection = mp.solutions.face_detection
            self._detector = self._mp_face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=MIN_FACE_CONFIDENCE,
            )
            LOGGER.info("FaceDetector initialized with confidence %.2f.", MIN_FACE_CONFIDENCE)
        except Exception as exc:
            LOGGER.exception("Failed to initialize FaceDetector: %s", exc)
            raise

    def detect(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[BBox]]:
        """
        Detect a face in frame.

        Returns:
            Tuple of (face_crop_160x160, bbox) or (None, None) when no face found.
        """
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._detector.process(rgb)
            if not results.detections:
                return None, None

            detection = results.detections[0]
            rel_box = detection.location_data.relative_bounding_box
            h, w = frame.shape[:2]

            x = max(0, int(rel_box.xmin * w))
            y = max(0, int(rel_box.ymin * h))
            bw = int(rel_box.width * w)
            bh = int(rel_box.height * h)
            x2 = min(w, x + bw)
            y2 = min(h, y + bh)

            if x >= x2 or y >= y2:
                LOGGER.warning("Invalid face bounding box computed.")
                return None, None

            face_crop = frame[y:y2, x:x2]
            if face_crop.size == 0:
                return None, None
            face_160 = cv2.resize(face_crop, (160, 160), interpolation=cv2.INTER_AREA)
            return face_160, (x, y, x2, y2)
        except Exception as exc:
            LOGGER.exception("Face detection failed: %s", exc)
            return None, None

    def draw_bbox(self, frame: np.ndarray, bbox: Optional[BBox]) -> np.ndarray:
        """Draw bounding box for debugging and return frame."""
        try:
            if bbox is None:
                return frame
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            return frame
        except Exception as exc:
            LOGGER.exception("Failed to draw bounding box: %s", exc)
            return frame
