"""Face embedding encoder module."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np


LOGGER = logging.getLogger(__name__)

try:
    import facial_recognition as fr  # type: ignore
except Exception:  # pragma: no cover - fallback for common package name
    import face_recognition as fr  # type: ignore


class FaceEncoder:
    """
    Encode detected faces into numerical embeddings.

    An embedding is a compact numeric representation (here, 128 floats) of distinctive
    facial features learned by a deep model. Storing embeddings rather than photos
    supports privacy and RGPD/GDPR principles: raw biometric images are not retained,
    reducing sensitive-data exposure while still enabling verification.
    """

    def encode(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """Return a 128-d face embedding vector, or None on failure."""
        try:
            if face_image.shape[:2] != (160, 160):
                LOGGER.warning("Expected 160x160 face image, got %s.", face_image.shape[:2])
            rgb = face_image[:, :, ::-1]
            encodings = fr.face_encodings(rgb)
            if not encodings:
                LOGGER.warning("No face encoding generated.")
                return None
            vector = np.asarray(encodings[0], dtype=np.float64)
            if vector.shape[0] != 128:
                LOGGER.warning("Unexpected embedding size %s.", vector.shape[0])
                return None
            return vector
        except Exception as exc:
            LOGGER.exception("Face encoding failed: %s", exc)
            return None
