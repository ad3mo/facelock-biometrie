"""Central configuration for FaceLock."""

SIMILARITY_THRESHOLD: float = 0.6
ABSENCE_TIMEOUT: int = 10
CAMERA_INDEX: int = 0
DB_PATH: str = "data/db/facelock.db"
ENCRYPTION_KEY_PATH: str = "data/db/.key"
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
MIN_FACE_CONFIDENCE: float = 0.85
