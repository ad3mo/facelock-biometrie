"""Database and encrypted embedding storage."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
from cryptography.fernet import Fernet

from config import DB_PATH, ENCRYPTION_KEY_PATH


LOGGER = logging.getLogger(__name__)


class DatabaseManager:
    """
    Manage local encrypted biometric templates with Privacy by Design.

    Privacy by Design in this module means:
    - No raw face photos are persisted to disk.
    - Only derived embeddings are kept.
    - Embeddings are encrypted at rest with a symmetric key.
    - Data deletion is supported to honor the right to be forgotten.
    """

    def __init__(self, db_path: str = DB_PATH, key_path: str = ENCRYPTION_KEY_PATH) -> None:
        self.db_path = Path(db_path)
        self.key_path = Path(key_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self._fernet = Fernet(self._load_or_create_key())
        self._initialize_db()

    def _load_or_create_key(self) -> bytes:
        try:
            if self.key_path.exists():
                key = self.key_path.read_bytes()
                LOGGER.info("Loaded existing encryption key.")
                return key
            key = Fernet.generate_key()
            self.key_path.write_bytes(key)
            LOGGER.info("Generated new encryption key.")
            return key
        except Exception as exc:
            LOGGER.exception("Failed to load/create encryption key: %s", exc)
            raise

    def _initialize_db(self) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT UNIQUE NOT NULL,
                        embedding BLOB NOT NULL,
                        created_at TIMESTAMP NOT NULL
                    )
                    """
                )
                conn.commit()
            LOGGER.info("Database initialized at %s.", self.db_path)
        except Exception as exc:
            LOGGER.exception("Database initialization failed: %s", exc)
            raise

    def save_user(self, username: str, embedding_array: np.ndarray) -> bool:
        """Encrypt and store user embedding."""
        try:
            raw = embedding_array.astype(np.float64).tobytes()
            encrypted = self._fernet.encrypt(raw)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO users (username, embedding, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (username, encrypted, datetime.utcnow().isoformat()),
                )
                conn.commit()
            LOGGER.info("Saved/updated user '%s'.", username)
            return True
        except Exception as exc:
            LOGGER.exception("Failed to save user '%s': %s", username, exc)
            return False

    def get_all_users(self) -> List[Tuple[str, np.ndarray]]:
        """Return list of tuples (username, decrypted_embedding_array)."""
        users: List[Tuple[str, np.ndarray]] = []
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute("SELECT username, embedding FROM users").fetchall()
            for username, blob in rows:
                decrypted = self._fernet.decrypt(blob)
                emb = np.frombuffer(decrypted, dtype=np.float64)
                users.append((username, emb))
            return users
        except Exception as exc:
            LOGGER.exception("Failed to load users: %s", exc)
            return users

    def delete_user(self, username: str) -> bool:
        """Delete user and biometric template."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM users WHERE username = ?", (username,))
                conn.commit()
            LOGGER.info("Deleted user '%s'.", username)
            return True
        except Exception as exc:
            LOGGER.exception("Failed to delete user '%s': %s", username, exc)
            return False

    def user_exists(self, username: str) -> bool:
        """Return True if user exists in DB."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT 1 FROM users WHERE username = ? LIMIT 1",
                    (username,),
                ).fetchone()
            return row is not None
        except Exception as exc:
            LOGGER.exception("Failed to check user existence '%s': %s", username, exc)
            return False
