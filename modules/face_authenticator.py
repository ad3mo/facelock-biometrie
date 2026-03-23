"""Face registration and authentication logic."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.distance import cosine

from config import SIMILARITY_THRESHOLD
from modules.database import DatabaseManager
from modules.face_encoder import FaceEncoder


LOGGER = logging.getLogger(__name__)


class FaceAuthenticator:
    """Compare embeddings against enrolled users and handle registration."""

    def __init__(self, db_manager: DatabaseManager, encoder: Optional[FaceEncoder] = None) -> None:
        self.db_manager = db_manager
        self.encoder = encoder or FaceEncoder()

    def authenticate(self, new_embedding: np.ndarray) -> Tuple[Optional[str], Optional[float]]:
        """Return best match (username, score) when score < threshold, else (None, None)."""
        try:
            users = self.db_manager.get_all_users()
            if not users:
                LOGGER.info("Authentication attempt: no users enrolled.")
                return None, None

            best_username: Optional[str] = None
            best_score: float = 1.0

            for username, stored_embedding in users:
                score = float(cosine(new_embedding, stored_embedding))
                if score < best_score:
                    best_score = score
                    best_username = username

            if best_username is not None and best_score < SIMILARITY_THRESHOLD:
                LOGGER.info(
                    "Authentication matched user='%s' with score=%.4f.",
                    best_username,
                    best_score,
                )
                return best_username, best_score

            LOGGER.info(
                "Authentication not matched. Best score=%.4f threshold=%.4f.",
                best_score,
                SIMILARITY_THRESHOLD,
            )
            return None, None
        except Exception as exc:
            LOGGER.exception("Authentication failed: %s", exc)
            return None, None

    def register_face(self, username: str, face_image: np.ndarray) -> bool:
        """
        Register face with 5 encodings and save mean embedding.

        Note: this method encodes the provided face image 5 times; callers may provide
        varying images by invoking method with updated captures if preferred.
        """
        try:
            embeddings = []
            for idx in range(5):
                emb = self.encoder.encode(face_image)
                if emb is None:
                    LOGGER.warning("Registration sample %d/5 failed for '%s'.", idx + 1, username)
                    continue
                embeddings.append(emb)

            if not embeddings:
                LOGGER.warning("Registration failed for '%s': no valid embeddings.", username)
                return False

            mean_embedding = np.mean(np.vstack(embeddings), axis=0)
            ok = self.db_manager.save_user(username, mean_embedding)
            LOGGER.info("Registration %s for user '%s'.", "succeeded" if ok else "failed", username)
            return ok
        except Exception as exc:
            LOGGER.exception("Register face failed for '%s': %s", username, exc)
            return False
