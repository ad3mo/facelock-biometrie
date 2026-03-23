"""FaceLock main entry point."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

from config import ABSENCE_TIMEOUT
from modules.camera_handler import CameraHandler
from modules.database import DatabaseManager
from modules.face_authenticator import FaceAuthenticator
from modules.face_detector import FaceDetector
from modules.face_encoder import FaceEncoder
from modules.system_controller import SystemController
from ui.enrollment_ui import EnrollmentUI


LOG_PATH = Path("data/facelock.log")
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def setup_logging() -> None:
    """Configure logging for console and file output."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
        ],
    )


def assert_no_photo_storage() -> None:
    """Ensure no raw photo files exist in project data folder."""
    data_dir = Path("data")
    if not data_dir.exists():
        return
    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS:
            raise AssertionError(f"Raw photo storage is not allowed: {path}")


def run_enrollment() -> None:
    """Launch enrollment interface."""
    app = EnrollmentUI()
    app.run()


def run_background_loop() -> None:
    """Run continuous background authentication and auto-lock logic."""
    logger = logging.getLogger(__name__)
    camera = CameraHandler()
    detector = FaceDetector()
    encoder = FaceEncoder()
    db = DatabaseManager()
    authenticator = FaceAuthenticator(db, encoder=encoder)
    system = SystemController()

    absence_start: Optional[float] = None

    try:
        while True:
            assert_no_photo_storage()

            frame = camera.read_frame()
            if frame is None:
                time.sleep(0.2)
                continue

            if not camera.check_lighting(frame):
                time.sleep(0.2)
                continue

            face_image, _ = detector.detect(frame)
            if face_image is None:
                if absence_start is None:
                    absence_start = time.time()
                elapsed = time.time() - absence_start
                if elapsed > ABSENCE_TIMEOUT:
                    logger.info(
                        "No face for %.2fs (> %ss). Locking session.",
                        elapsed,
                        ABSENCE_TIMEOUT,
                    )
                    system.lock_session()
                    absence_start = None
                time.sleep(0.1)
                continue

            absence_start = None
            embedding = encoder.encode(face_image)
            if embedding is None:
                logger.info("Face detected but embedding failed.")
                time.sleep(0.1)
                continue

            username, score = authenticator.authenticate(embedding)
            if username is None:
                logger.info("Unknown face detected.")
            else:
                logger.info("Authenticated user=%s score=%.4f.", username, score)
                if system.is_session_locked():
                    # Windows secure desktop prevents direct unlock from userland.
                    logger.info(
                        "User '%s' recognized while session locked. Manual unlock required.",
                        username,
                    )
                else:
                    system.keep_alive()

            time.sleep(0.1)
    except KeyboardInterrupt:
        logger.info("FaceLock stopped by user.")
    except Exception as exc:
        logger.exception("Fatal error in main loop: %s", exc)
    finally:
        camera.release()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="FaceLock facial authentication daemon.")
    parser.add_argument(
        "--enroll",
        action="store_true",
        help="Launch enrollment UI instead of background daemon.",
    )
    return parser.parse_args()


def main() -> None:
    """Program entrypoint."""
    setup_logging()
    args = parse_args()
    if args.enroll:
        run_enrollment()
    else:
        run_background_loop()


if __name__ == "__main__":
    main()
