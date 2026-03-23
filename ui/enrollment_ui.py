"""Enrollment UI for FaceLock."""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import customtkinter as ctk
import cv2
import numpy as np
import tkinter as tk
from tkinter import messagebox

from modules.camera_handler import CameraHandler
from modules.database import DatabaseManager
from modules.face_detector import FaceDetector
from modules.face_encoder import FaceEncoder


LOGGER = logging.getLogger(__name__)


class EnrollmentUI:
    """CustomTkinter UI to enroll and delete FaceLock users."""

    def __init__(self) -> None:
        self.db = DatabaseManager()
        self.camera = CameraHandler()
        self.detector = FaceDetector()
        self.encoder = FaceEncoder()
        self.current_face: Optional[np.ndarray] = None
        self.current_bbox = None

        ctk.set_appearance_mode("dark")
        self.app = ctk.CTk()
        self.app.title("FaceLock - Enrollment")
        self.app.geometry("900x650")
        self.app.protocol("WM_DELETE_WINDOW", self._on_close)

        self.video_label = ctk.CTkLabel(self.app, text="")
        self.video_label.pack(pady=10)

        self.status_indicator = ctk.CTkLabel(self.app, text="No face", fg_color="red", corner_radius=8)
        self.status_indicator.pack(pady=4)

        controls = ctk.CTkFrame(self.app)
        controls.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(controls, text="Username:").pack(side="left", padx=8)
        self.username_entry = ctk.CTkEntry(controls, width=220)
        self.username_entry.pack(side="left", padx=8)

        self.enroll_button = ctk.CTkButton(controls, text="Enroll User", command=self._enroll_user)
        self.enroll_button.pack(side="left", padx=8)

        self.delete_button = ctk.CTkButton(controls, text="Delete User", command=self._delete_user)
        self.delete_button.pack(side="left", padx=8)

        self.progress = ctk.CTkProgressBar(self.app)
        self.progress.set(0)
        self.progress.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(self.app, text="Enrolled Users").pack(pady=(6, 0))
        self.users_frame = ctk.CTkScrollableFrame(self.app, width=500, height=180)
        self.users_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self._refresh_users()
        self._update_feed()

    def run(self) -> None:
        """Start the enrollment window loop."""
        try:
            self.app.mainloop()
        except Exception as exc:
            LOGGER.exception("Enrollment UI main loop failed: %s", exc)
        finally:
            self.camera.release()

    def _update_feed(self) -> None:
        try:
            frame = self.camera.read_frame()
            if frame is not None:
                face_crop, bbox = self.detector.detect(frame)
                self.current_face = face_crop
                self.current_bbox = bbox
                preview = self.detector.draw_bbox(frame.copy(), bbox)
                if bbox is not None:
                    self.status_indicator.configure(text="Face detected", fg_color="green")
                else:
                    self.status_indicator.configure(text="No face", fg_color="red")

                rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                ok, encoded = cv2.imencode(".png", rgb)
                if ok:
                    photo = tk.PhotoImage(data=encoded.tobytes())
                    self.video_label.configure(image=photo)
                    self.video_label.image = photo
            self.app.after(30, self._update_feed)
        except Exception as exc:
            LOGGER.exception("Failed to update video feed: %s", exc)
            self.app.after(300, self._update_feed)

    def _capture_samples(self, total: int = 5, delay_s: float = 0.5) -> List[np.ndarray]:
        samples: List[np.ndarray] = []
        self.progress.set(0)
        self.app.update_idletasks()

        for idx in range(total):
            frame = self.camera.read_frame()
            if frame is None:
                continue
            face_crop, _ = self.detector.detect(frame)
            if face_crop is not None:
                samples.append(face_crop)
            self.progress.set((idx + 1) / total)
            self.app.update_idletasks()
            time.sleep(delay_s)
        return samples

    def _enroll_user(self) -> None:
        username = self.username_entry.get().strip()
        if not username:
            messagebox.showerror("Error", "Username is required.")
            return

        try:
            samples = self._capture_samples()
            embeddings = []
            for sample in samples:
                emb = self.encoder.encode(sample)
                if emb is not None:
                    embeddings.append(emb)

            if len(embeddings) == 0:
                messagebox.showerror("Enrollment Failed", "No valid face samples captured.")
                return

            mean_embedding = np.mean(np.vstack(embeddings), axis=0)
            ok = self.db.save_user(username, mean_embedding)
            if ok:
                messagebox.showinfo("Success", f"User '{username}' enrolled successfully.")
                self._refresh_users()
            else:
                messagebox.showerror("Error", "Could not save user.")
        except Exception as exc:
            LOGGER.exception("Enrollment failed for '%s': %s", username, exc)
            messagebox.showerror("Error", f"Enrollment failed: {exc}")

    def _delete_user(self) -> None:
        username = self.username_entry.get().strip()
        if not username:
            messagebox.showerror("Error", "Enter username to delete.")
            return
        if not messagebox.askyesno("Confirm", f"Delete user '{username}'?"):
            return
        ok = self.db.delete_user(username)
        if ok:
            messagebox.showinfo("Deleted", f"User '{username}' deleted.")
            self._refresh_users()
        else:
            messagebox.showerror("Error", "Deletion failed.")

    def _refresh_users(self) -> None:
        for child in self.users_frame.winfo_children():
            child.destroy()
        users = self.db.get_all_users()
        if not users:
            ctk.CTkLabel(self.users_frame, text="No enrolled users yet.").pack(anchor="w", padx=8, pady=3)
            return
        for username, _ in users:
            ctk.CTkLabel(self.users_frame, text=username).pack(anchor="w", padx=8, pady=3)

    def _on_close(self) -> None:
        self.camera.release()
        self.app.destroy()
