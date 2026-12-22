"""Face landmarks from MediaPipe, for the recorder, the local pages and the live program."""

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from . import VENDOR

MODEL = VENDOR / "usr2" / "preprocessing" / "face_landmarker.task"
MISSING = np.full((478, 2), np.nan, np.float32)


class Tracker:
    def __init__(self):
        self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO, num_faces=1))
        self._ms = -1

    def __call__(self, rgb: np.ndarray, t: float) -> np.ndarray:
        """x,y in 0..1 for 478 points, or NaN when no face is seen. t is in seconds."""
        self._ms = max(self._ms + 1, int(t * 1000))  # MediaPipe requires strictly rising times
        r = self._face.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), self._ms)
        if not r.face_landmarks:
            return MISSING
        return np.array([(p.x, p.y) for p in r.face_landmarks[0][:478]], np.float32)

    def close(self):
        self._face.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def track_all(frames, times) -> np.ndarray:
    with Tracker() as track:
        return np.stack([track(f, t) for f, t in zip(frames, times)])
