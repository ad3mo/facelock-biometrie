"""Windows system lock/sleep control helpers."""

from __future__ import annotations

import ctypes
import logging
import platform

import pyautogui


LOGGER = logging.getLogger(__name__)


class SystemController:
    """Control Windows session behavior (lock state and keep-alive)."""

    def __init__(self) -> None:
        self._is_windows = platform.system().lower() == "windows"
        if not self._is_windows:
            LOGGER.error("SystemController requires Windows. Current OS: %s", platform.system())

    def lock_session(self) -> bool:
        """Lock the current workstation session."""
        try:
            if not self._is_windows:
                LOGGER.error("Lock session is unsupported on non-Windows OS.")
                return False
            result = ctypes.windll.user32.LockWorkStation()  # type: ignore[attr-defined]
            ok = bool(result)
            LOGGER.info("LockWorkStation result=%s", ok)
            return ok
        except Exception as exc:
            LOGGER.exception("Failed to lock session: %s", exc)
            return False

    def is_session_locked(self) -> bool:
        """Return True when input desktop is unavailable (heuristic for lock state)."""
        try:
            if not self._is_windows:
                LOGGER.error("Session lock detection is unsupported on non-Windows OS.")
                return False
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            h_desktop = user32.OpenInputDesktop(0, False, 0x0100)
            if h_desktop:
                user32.CloseDesktop(h_desktop)
                return False
            return True
        except Exception as exc:
            LOGGER.exception("Failed to detect lock state: %s", exc)
            return False

    def keep_alive(self) -> bool:
        """Move mouse by 1 pixel and back to prevent sleep."""
        try:
            x, y = pyautogui.position()
            pyautogui.moveTo(x + 1, y, duration=0.05)
            pyautogui.moveTo(x, y, duration=0.05)
            LOGGER.debug("Keep-alive mouse move executed.")
            return True
        except Exception as exc:
            LOGGER.exception("Keep-alive failed: %s", exc)
            return False
